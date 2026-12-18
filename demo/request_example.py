"""A request template for the API: one flag per request field; prints the forecast and the advice.

    uv run python demo/request_example.py --appliance dishwasher
    uv run python demo/request_example.py --appliance tumble_dryer --deadline 2010-03-02T23:00
    uv run python demo/request_example.py --appliance washing_machine --hours 1 --power-kw 2.0 --subscribed-kva 9
    uv run python demo/request_example.py --url http://localhost:8001 --at 2009-12-24T20:00
    uv run python demo/request_example.py --appliance dishwasher --html     # also show the answer in the browser

The readings are the 26 hours before --at, taken from the raw dataset (run `make pipeline` or the
download step once to get it); without the file, a made-up daily pattern is sent instead.
"""

import argparse
import json
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from answer_page import write_page  # demo/answer_page.py, next to this script

RAW_FILE = Path("data/raw/household_power_consumption.txt")
HTML_PAGE = Path("data/answer.html")
FIELDS = [
    "global_active_power",
    "global_reactive_power",
    "voltage",
    "global_intensity",
    "sub_metering_1",
    "sub_metering_2",
    "sub_metering_3",
]


def real_readings(start: datetime, end: datetime) -> list[dict[str, Any]]:
    """Minute rows from the raw file with start <= ts < end; missing values ('?' or empty) become null."""
    rows = []
    with RAW_FILE.open() as file:
        next(file)  # header
        for line in file:
            date, time, *values = line.strip().split(";")
            ts = datetime.strptime(f"{date} {time}", "%d/%m/%Y %H:%M:%S")
            if ts >= end:
                break
            if ts >= start:
                row = {name: None if v in ("?", "") else float(v) for name, v in zip(FIELDS, values, strict=True)}
                rows.append({"ts": ts.isoformat(), **row})
    return rows


def made_up_readings(start: datetime, end: datetime) -> list[dict[str, Any]]:
    minutes = int((end - start).total_seconds() // 60)
    # list of hour indices corresponding to each minute in the range
    hour_of = [(start.hour + i // 60) % 24 for i in range(minutes)]
    return [
        {"ts": (start + timedelta(minutes=i)).isoformat(), "global_active_power": 0.5 + hour_of[i] / 24}
        for i in range(minutes)
    ]


def post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    """POST request to `url` with JSON `body` and return the parsed JSON response as a dictionary."""
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:  # when API returns an error response
        raise SystemExit(f"{error.code} from {url}: {error.read().decode()}") from None
    except urllib.error.URLError as error:  # when the API cannot be reached
        raise SystemExit(f"Cannot reach {url}: {error.reason}. Is the API running?") from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000", help="API address (Kubernetes: localhost:8001)")
    parser.add_argument("--at", default="2010-03-02T18:00", help="forecast from this hour; the 26 h before are sent")
    # /advise fields
    parser.add_argument(
        "--appliance", default="tumble_dryer", help="washing_machine, tumble_dryer, dishwasher, air_conditioner"
    )
    parser.add_argument("--deadline", help="the run must be finished by this time, e.g. 2010-03-03T07:00")
    parser.add_argument("--hours", type=float, help="run length in hours, instead of the configured one")
    parser.add_argument("--power-kw", type=float, help="appliance power in kW, instead of the configured one")
    parser.add_argument("--subscribed-kva", type=int, help="subscribed power: 3, 6, 9, 12, 15, 18, 24, 30 or 36")
    parser.add_argument("--html", action="store_true", help=f"also write the answer to {HTML_PAGE} and open it")
    args = parser.parse_args()

    end = datetime.fromisoformat(args.at)
    start = end - timedelta(hours=26)
    readings = real_readings(start, end) if RAW_FILE.exists() else made_up_readings(start, end)
    options = {
        "appliance": args.appliance,
        "deadline": args.deadline,
        "hours": args.hours,
        "power_kw": args.power_kw,
        "subscribed_kva": args.subscribed_kva,
    }
    # keep only the entries that are not None
    options = {name: value for name, value in options.items() if value is not None}
    source = "real" if RAW_FILE.exists() else "made-up"
    print(f"POST {args.url}/advise  {json.dumps({'readings': f'<{len(readings)} {source} readings>', **options})}\n")

    forecast = post(f"{args.url}/forecast", {"readings": readings})
    print(f"Forecast from {forecast['forecast_from']} by model {forecast['model']}")
    print(f"{'hour':<17} {'energy kWh (P10 / P50 / P90)':<30} peak kW P90")
    for hour in forecast["hours"]:
        e, p = hour["energy_kwh"], hour["peak_kw"]
        # build energy string (the 3 quantiles) for display like this: 0.37 /  0.91 /  2.26
        energy = " / ".join("  -  " if v is None else f"{v:5.2f}" for v in (e["p10"], e["p50"], e["p90"]))
        # build peak string for display, showing P90 value or "-" if not available
        peak = "-" if p["p90"] is None else f"{p['p90']:.2f}"
        print(f"{hour['hour'][:16]:<17} {energy:<30} {peak}")

    advice = post(f"{args.url}/advise", {"readings": readings, **options})
    print(f"\nAdvice for {args.appliance}:")
    if advice["start"] is None:
        print(f"  no safe start: {advice['reason']}")
    else:
        print(f"  start {advice['start']}, end {advice['end']}")
        print(f"  cost EUR {advice['cost_eur']:.2f}, if started now {advice['cost_if_now_eur']:.2f}")
        print(f"  saving EUR {advice['saving_eur']:.2f}")
    for rejected in advice["rejected"][:5]:
        print(f"  rejected {rejected['start']}: {rejected['reason']}")

    if args.html:
        page = write_page(HTML_PAGE, {"at": args.at, **options}, forecast, advice)
        print(f"\nAnswer page: {page.resolve()}")
        webbrowser.open(page.resolve().as_uri())


if __name__ == "__main__":
    main()
