# SPDX-License-Identifier: AGPL-3.0-only
"""Licenses of reference photos: normalization to SPDX identifiers and the allow list.

Owner decision (2026-12-06): photos shown in the app are CC0, public domain, or any version of
CC BY or CC BY-SA. Anything else (NC, ND, GFDL only, Free Art License, unknown) is rejected.
"""

from __future__ import annotations

import re

# Public domain files on Commons (PD-old, PD-USGov, Public Domain Mark...) carry no single SPDX
# license: they share this identifier.
PUBLIC_DOMAIN = "LicenseRef-Public-Domain"
# Licenses that require the author to be credited.
ATTRIBUTION_PREFIX = "CC-BY"

_CC = re.compile(r"^cc-(by|by-sa)-(\d\.\d)(?:-([a-z]{2,3}|igo))?$")
# iNaturalist open data codes; iNaturalist licenses photos under the 4.0 versions.
INATURALIST = {"CC0": "CC0-1.0", "CC-BY": "CC-BY-4.0", "CC-BY-SA": "CC-BY-SA-4.0"}


def commons_license(code: str | None, short_name: str | None = None) -> str | None:
    """SPDX identifier of a Commons file license, or None when it is not allowed.

    ``code`` is the ``License`` field of the file's extended metadata (``cc-by-sa-4.0``,
    ``cc0``, ``pd``...), ``short_name`` its ``LicenseShortName`` (``Public domain``...).
    """
    value = (code or "").strip().lower()
    # Multi-version tags ("cc-by-sa-3.0,2.5,2.0,1.0"): the first, most recent, version.
    value = value.split(",")[0].removesuffix("-migrated")
    if value in ("cc0", "cc0-1.0", "cc-zero"):
        return "CC0-1.0"
    if value in ("pd", "pdm", "public domain") or (
        not value and (short_name or "").strip().lower() == "public domain"
    ):
        return PUBLIC_DOMAIN
    match = _CC.match(value)
    if not match:
        return None
    kind, version, port = match.groups()
    spdx = f"CC-{kind.upper()}-{version}"
    return f"{spdx}-{port.upper()}" if port else spdx


def inaturalist_license(code: str | None) -> str | None:
    """SPDX identifier of an iNaturalist open data license code, or None when not allowed."""
    return INATURALIST.get((code or "").strip())


def needs_attribution(license: str) -> bool:
    return license.startswith(ATTRIBUTION_PREFIX)
