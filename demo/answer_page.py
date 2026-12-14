"""Write the API's forecast and advice as a small HTML page (used by ``request_example.py --html``).

Standard library only: the charts are plain SVG, so the page works offline.
"""

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

WIDTH, HEIGHT, PAD = 720, 220, 56
STYLE = """
body { font-family: system-ui, sans-serif; max-width: 780px; margin: 2rem auto; color: #222; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 2rem; }
.card { border: 1px solid #ddd; border-radius: 8px; padding: 1rem 1.2rem; background: #fafafa; }
.muted { color: #666; font-size: 0.9rem; } code { background: #eee; padding: 0 4px; border-radius: 4px; }
svg text { font-size: 11px; fill: #555; }
"""


def _hour(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _y(value: float, top: float) -> float:
    return HEIGHT - PAD - value / top * (HEIGHT - 2 * PAD)


def _rect(x: float, y: float, width: float, height: float, color: str) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" fill="{color}"/>'


def _axes(hours: list[dict[str, Any]], top: float, unit: str) -> list[str]:
    """Baseline, the top value and a time label every 3 hours."""
    step = (WIDTH - 2 * PAD) / len(hours)
    parts = [
        f'<line x1="{PAD}" y1="{HEIGHT - PAD}" x2="{WIDTH - PAD}" y2="{HEIGHT - PAD}" stroke="#999"/>',
        f'<text x="4" y="{PAD + 4}">{top:.1f} {unit}</text>',
        f'<text x="4" y="{HEIGHT - PAD + 4}">0</text>',
    ]
    for i, hour in enumerate(hours):
        if i % 3 == 0:
            label = _hour(hour["hour"]).strftime("%H:00")
            parts.append(f'<text x="{PAD + i * step + 2:.0f}" y="{HEIGHT - PAD + 16}">{label}</text>')
    return parts


def energy_chart(hours: list[dict[str, Any]]) -> str:
    """P10-P90 range as a light bar per hour, P50 as a dark mark."""
    values = [h["energy_kwh"] for h in hours]
    top = max((v["p90"] for v in values if v["p90"] is not None), default=1.0) or 1.0
    step = (WIDTH - 2 * PAD) / len(hours)
    parts = _axes(hours, top, "kWh")
    for i, v in enumerate(values):
        x = PAD + i * step + 2
        if v["p10"] is not None and v["p90"] is not None:
            y90, y10 = _y(v["p90"], top), _y(v["p10"], top)
            parts.append(_rect(x, y90, step - 4, y10 - y90, "#c9d8f0"))
        if v["p50"] is not None:
            y50 = _y(v["p50"], top)
            parts.append(_rect(x, y50 - 1, step - 4, 2, "#2f5fa7"))
    return f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" width="100%">{"".join(parts)}</svg>'


def peak_chart(hours: list[dict[str, Any]], advice: dict[str, Any]) -> str:
    """P90 peak per hour; the hours of the recommended run are green."""
    run_start = _hour(advice["start"]) if advice["start"] else None
    run_end = _hour(advice["end"]) if advice["end"] else None
    peaks = [h["peak_kw"]["p90"] for h in hours]
    top = max((p for p in peaks if p is not None), default=1.0) or 1.0
    step = (WIDTH - 2 * PAD) / len(hours)
    parts = _axes(hours, top, "kW")
    for i, (hour, peak) in enumerate(zip(hours, peaks, strict=True)):
        if peak is None:
            continue
        start = _hour(hour["hour"])
        in_run = run_start is not None and run_end is not None and run_start <= start < run_end
        y = _y(peak, top)
        color = "#3a9d5d" if in_run else "#b9b9b9"
        x = PAD + i * step + 2
        parts.append(_rect(x, y, step - 4, HEIGHT - PAD - y, color))
    return f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" width="100%">{"".join(parts)}</svg>'


def advice_card(advice: dict[str, Any], appliance: str) -> str:
    if advice["start"] is None:
        reason = html.escape(advice["reason"])
        return f'<div class="card"><b>No safe start</b> for {html.escape(appliance)}: {reason}</div>'
    start, end = _hour(advice["start"]), _hour(advice["end"])
    lines = [
        f"<b>Start {html.escape(appliance)} at {start:%H:%M}</b> ({start:%d %b %Y}), done at {end:%H:%M}",
        f"Cost: EUR {advice['cost_eur']:.2f}",
    ]
    if advice["cost_if_now_eur"] is not None:
        lines.append(f"If started now: EUR {advice['cost_if_now_eur']:.2f}, saving EUR {advice['saving_eur']:.2f}")
    return '<div class="card">' + "<br>".join(lines) + "</div>"


def write_page(path: Path, request: dict[str, Any], forecast: dict[str, Any], advice: dict[str, Any]) -> Path:
    """Write the page and return its path."""
    hours = forecast["hours"]
    rejected = "".join(
        f"<li><code>{_hour(r['start']):%H:%M}</code> {html.escape(r['reason'])}</li>" for r in advice["rejected"][:8]
    )
    body = f"""
<h1>power-forecast answer</h1>
<p class="muted">Request: <code>{html.escape(json.dumps(request))}</code><br>
Forecast from {_hour(forecast["forecast_from"]):%d %b %Y %H:%M}, model <code>{html.escape(forecast["model"])}</code></p>
<h2>Advice</h2>
{advice_card(advice, request.get("appliance", ""))}
{f"<p class='muted'>Rejected starts (first 8):</p><ul class='muted'>{rejected}</ul>" if rejected else ""}
<h2>Energy forecast, next 24 hours</h2>
<p class="muted">Light bar: P10-P90 range. Dark mark: P50.</p>
{energy_chart(hours)}
<h2>Peak power, P90</h2>
<p class="muted">Green: the hours of the recommended run.</p>
{peak_chart(hours, advice)}
"""
    page = '<!DOCTYPE html><html><head><meta charset="utf-8"><title>power-forecast answer</title>'
    page += f"<style>{STYLE}</style></head><body>{body}</body></html>"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
