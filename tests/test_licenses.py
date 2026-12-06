# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import pytest

from dexterite_inference.importer.licenses import (
    PUBLIC_DOMAIN,
    commons_license,
    inaturalist_license,
    needs_attribution,
)


@pytest.mark.parametrize(
    ("code", "short", "expected"),
    [
        ("cc-by-sa-4.0", "CC BY-SA 4.0", "CC-BY-SA-4.0"),
        ("cc-by-2.0", "CC BY 2.0", "CC-BY-2.0"),
        ("cc-by-sa-3.0-de", "CC BY-SA 3.0 de", "CC-BY-SA-3.0-DE"),
        ("cc-by-3.0-igo", None, "CC-BY-3.0-IGO"),
        ("cc-by-sa-3.0,2.5,2.0,1.0", None, "CC-BY-SA-3.0"),
        ("cc-by-sa-3.0-migrated", None, "CC-BY-SA-3.0"),
        ("cc0", "CC0", "CC0-1.0"),
        ("pd", "Public domain", PUBLIC_DOMAIN),
        (None, "Public domain", PUBLIC_DOMAIN),
        # Refused: NC, ND, GFDL only, Free Art License, unknown.
        ("cc-by-nc-sa-4.0", None, None),
        ("cc-by-nd-4.0", None, None),
        ("gfdl", "GFDL", None),
        ("fal", "FAL", None),
        ("", "Attribution", None),
        (None, None, None),
    ],
)
def test_commons_license(code: str | None, short: str | None, expected: str | None) -> None:
    assert commons_license(code, short) == expected


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("CC0", "CC0-1.0"),
        ("CC-BY", "CC-BY-4.0"),
        ("CC-BY-SA", "CC-BY-SA-4.0"),
        ("CC-BY-NC", None),
        ("CC-BY-NC-SA", None),
        ("CC-BY-ND", None),
        ("", None),
    ],
)
def test_inaturalist_license(code: str, expected: str | None) -> None:
    assert inaturalist_license(code) == expected


def test_needs_attribution() -> None:
    assert needs_attribution("CC-BY-SA-3.0-DE")
    assert not needs_attribution("CC0-1.0")
    assert not needs_attribution(PUBLIC_DOMAIN)
