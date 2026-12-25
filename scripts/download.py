"""Fetch immutable official UCI release and verify SHA256."""

import hashlib
import urllib.request
from src.data.reviews import ARCHIVE

URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
EXPECTED = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"


def download():
    """Download only if not present; reject modified source bytes."""
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        urllib.request.urlretrieve(URL, ARCHIVE)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Dataset checksum mismatch")


if __name__ == "__main__":
    download()
