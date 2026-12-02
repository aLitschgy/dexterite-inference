# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import pytest

from dexterite_inference.settings import SettingsError, languages, parse_languages


def test_default_languages() -> None:
    assert parse_languages(None) == ("en", "fr")
    assert parse_languages("  ") == ("en", "fr")


def test_english_is_always_included_and_order_kept() -> None:
    assert parse_languages("fr, DE,fr,") == ("en", "fr", "de")
    assert parse_languages("de,en") == ("de", "en")


def test_invalid_code_is_rejected() -> None:
    with pytest.raises(SettingsError):
        parse_languages("en,français")


def test_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEXTERITE_LANGUAGES", "fr,es")
    assert languages() == ("en", "fr", "es")
