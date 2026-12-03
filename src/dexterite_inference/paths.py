# SPDX-License-Identifier: AGPL-3.0-only
"""Locations of imported data and generated artefacts."""

from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    """Data root: ``$DEXTERITE_DATA_DIR`` or ``./data``."""
    return Path(os.environ.get("DEXTERITE_DATA_DIR", "data")).resolve()


def models_dir() -> Path:
    """Model root: ``$DEXTERITE_MODELS_DIR`` or ``./models``."""
    return Path(os.environ.get("DEXTERITE_MODELS_DIR", "models")).resolve()
