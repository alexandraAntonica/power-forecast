"""Download and extract the UCI household power consumption dataset."""

import logging
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from power_forecast.io.checksum import ChecksumMismatchError, verify_sha256

logger = logging.getLogger(__name__)


class DownloadError(Exception):
    """Raised when a file cannot be downloaded after all retries."""


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str,
    retries: int = 3,
    backoff_seconds: float = 2.0,
    timeout_seconds: float = 60.0,
) -> Path:
    """Download `url` to `dest`, verify its checksum, and retry on failure.

    If `dest` already exists with the right checksum, nothing is downloaded.
    """
    if dest.exists():
        try:
            verify_sha256(dest, expected_sha256)
            logger.info("Using cached file %s", dest)
            return dest
        except ChecksumMismatchError:
            logger.warning("Cached file %s is corrupt; downloading again", dest)
            dest.unlink()

    # also create parent directories if they don't exist and show no errors if they already exist
    dest.parent.mkdir(parents=True, exist_ok=True)
    # create a temporary file path for the download to avoid incomplete files being mistaken as complete
    # fault tolerance: if the download is interrupted, the incomplete file won't be mistaken as complete
    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout_seconds) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            verify_sha256(tmp, expected_sha256)
            tmp.replace(dest)
            logger.info("Downloaded %s", dest)
            return dest
        except (OSError, ChecksumMismatchError) as exc:
            tmp.unlink(missing_ok=True)
            logger.warning("Download attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(backoff_seconds * 2 ** (attempt - 1))

    raise DownloadError(f"Could not download {url} after {retries} attempts")


def extract_zip(archive: Path, dest_dir: Path) -> list[Path]:
    """Extract `archive` into `dest_dir` and return the extracted paths."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest_dir)
        return [dest_dir / name for name in zf.namelist()]
