import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path
from urllib.error import URLError

import pytest

from power_forecast.io import download
from power_forecast.io.download import DownloadError, download_file, extract_zip

CONTENT = b"fake zip bytes"
SHA = hashlib.sha256(CONTENT).hexdigest()
URL = "https://example.com/data.zip"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download.time, "sleep", lambda _: None)


def fake_urlopen(responses: list[bytes | Exception]):
    """Return a fake urlopen that yields each response (or raises it) in order."""
    calls = iter(responses)

    def _urlopen(url: str, timeout: float) -> io.BytesIO:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return io.BytesIO(result)

    return _urlopen


def test_downloads_and_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([CONTENT]))
    dest = tmp_path / "data.zip"

    assert download_file(URL, dest, SHA) == dest
    assert dest.read_bytes() == CONTENT
    assert not (tmp_path / "data.zip.part").exists()


def test_uses_cache_without_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "data.zip"
    dest.write_bytes(CONTENT)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([]))  # any call would fail

    assert download_file(URL, dest, SHA) == dest


def test_redownloads_corrupt_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "data.zip"
    dest.write_bytes(b"corrupt")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([CONTENT]))

    download_file(URL, dest, SHA)
    assert dest.read_bytes() == CONTENT


def test_retries_after_network_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([URLError("down"), CONTENT]))

    download_file(URL, tmp_path / "data.zip", SHA)


def test_retries_after_checksum_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([b"wrong bytes", CONTENT]))

    download_file(URL, tmp_path / "data.zip", SHA)


def test_raises_after_all_retries_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([URLError("down")] * 3))

    with pytest.raises(DownloadError):
        download_file(URL, tmp_path / "data.zip", SHA, retries=3)
    assert not (tmp_path / "data.zip.part").exists()


def test_extract_zip(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("household_power_consumption.txt", "Date;Time\n")

    extracted = extract_zip(archive, tmp_path / "raw")

    assert extracted == [tmp_path / "raw" / "household_power_consumption.txt"]
    assert extracted[0].read_text() == "Date;Time\n"
