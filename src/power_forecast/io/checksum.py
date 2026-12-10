"""SHA-256 checksums for verifying downloaded files."""

import hashlib
from pathlib import Path

_CHUNK_SIZE = 1 << 20  # 1 MiB


class ChecksumMismatchError(Exception):
    """Raised when a file's SHA-256 does not match the expected value."""


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in chunks to keep memory low."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    """Raise ChecksumMismatchError if the file's SHA-256 differs from `expected`."""
    actual = sha256_of(path)
    if actual != expected.lower():
        raise ChecksumMismatchError(f"Checksum mismatch for {path}: expected {expected}, got {actual}")
