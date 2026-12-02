# SPDX-License-Identifier: AGPL-3.0-only
"""Download published data archives (never scrape website APIs)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx

_CHUNK = 1024 * 1024


class ChecksumMismatchError(RuntimeError):
    pass


def download(url: str, dest: Path, expected_sha256: str | None = None) -> str:
    """Download ``url`` to ``dest`` and return the file's SHA-256.

    The file is written to ``dest.part`` and then renamed, so a truncated archive never takes
    the place of a good one. When ``expected_sha256`` is given and does not match, the partial
    file is removed and an error is raised.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
        response.raise_for_status()
        with part.open("wb") as f:
            for chunk in response.iter_bytes(_CHUNK):
                f.write(chunk)
                digest.update(chunk)
    actual = digest.hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        part.unlink(missing_ok=True)
        raise ChecksumMismatchError(f"{url}: SHA-256 {actual}, expected {expected_sha256}")
    part.replace(dest)
    return actual
