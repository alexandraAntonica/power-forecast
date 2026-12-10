import hashlib
from pathlib import Path

import pytest

from power_forecast.io.checksum import ChecksumMismatchError, sha256_of, verify_sha256

CONTENT = b"Date;Time;Global_active_power\n"
EXPECTED = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def sample_file(tmp_path: Path) -> Path:
    file = tmp_path / "sample.txt"
    file.write_bytes(CONTENT)
    return file


def test_sha256_of_matches_hashlib(sample_file: Path) -> None:
    assert sha256_of(sample_file) == EXPECTED


def test_verify_sha256_passes_for_matching_hash(sample_file: Path) -> None:
    verify_sha256(sample_file, EXPECTED.upper())  # should not raise


def test_verify_sha256_raises_on_mismatch(sample_file: Path) -> None:
    with pytest.raises(ChecksumMismatchError, match="Checksum mismatch"):
        verify_sha256(sample_file, "0" * 64)
