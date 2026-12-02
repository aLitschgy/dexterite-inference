# SPDX-License-Identifier: AGPL-3.0-only
"""Instance settings read from the environment (set in the Docker ``.env`` file)."""

from __future__ import annotations

import os
import re

DEFAULT_LANGUAGE = "en"
DEFAULT_LANGUAGES = ("en", "fr")
LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}$")


class SettingsError(ValueError):
    """An environment setting has an invalid value."""


def parse_languages(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated list of ISO 639 codes, e.g. ``"en,fr,de"``.

    English is always included: it is the default UI language. Order is kept, duplicates removed.
    """
    if value is None or not value.strip():
        return DEFAULT_LANGUAGES
    codes: list[str] = []
    for raw in value.split(","):
        code = raw.strip().lower()
        if not code:
            continue
        if not LANGUAGE_CODE.match(code):
            raise SettingsError(f"Invalid language code in DEXTERITE_LANGUAGES: {raw.strip()!r}")
        if code not in codes:
            codes.append(code)
    if DEFAULT_LANGUAGE not in codes:
        codes.insert(0, DEFAULT_LANGUAGE)
    return tuple(codes)


def languages() -> tuple[str, ...]:
    """Name languages of this instance: ``$DEXTERITE_LANGUAGES`` or ``en,fr``."""
    return parse_languages(os.environ.get("DEXTERITE_LANGUAGES"))
