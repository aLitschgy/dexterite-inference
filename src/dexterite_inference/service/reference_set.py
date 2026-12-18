# SPDX-License-Identifier: AGPL-3.0-only
"""Reference set of the inference service, read from a reference bundle.

The service proposes only the identifiable species of the bundle the server imported: it reads
their text embeddings, scientific names and preferred common names from the bundle, never from
the import pipeline's working files. Loading checks the embeddings (SHA-256, model revision,
shape, species) and refuses a bundle that does not match, rather than proposing species the
server does not know.

Runtime-safe: no PyTorch import here.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from dexterite_inference.manifest import sha256_file
from dexterite_inference.model import bioclip

FORMAT = "dexterite-reference"
FORMAT_VERSION = 2
EMBEDDINGS_FILE = "text_embeddings.npy"
EMBEDDING_KEYS_FILE = "text_embeddings_keys.npy"
BUNDLE_DIR_ENV = "DEXTERITE_BUNDLE_DIR"


class ReferenceSetError(RuntimeError):
    """The bundle cannot be used by the inference service."""


@dataclass(frozen=True)
class ReferenceSet:
    version: str
    embeddings: np.ndarray
    """L2-normalized text embeddings, one row per species of ``species``."""
    species: pl.DataFrame
    """``gbif_key, scientific_name`` in the row order of ``embeddings``."""
    names: pl.DataFrame
    """Preferred common names ``gbif_key, lang, name`` in the service languages."""
    logit_scale: float
    prompt_style: str


def find_bundle(data: Path, environ: Mapping[str, str] = os.environ) -> Path:
    """``$DEXTERITE_BUNDLE_DIR``, otherwise the latest export in ``<data>/bundle/``.

    The latest is the one with the most recent ``created_at``: version names need not be dates.
    """
    if chosen := environ.get(BUNDLE_DIR_ENV):
        return Path(chosen)
    candidates = []
    for manifest in (data / "bundle").glob("*/manifest.json"):
        created_at = json.loads(manifest.read_text(encoding="utf-8")).get("created_at", "")
        candidates.append((created_at, manifest.parent))
    if not candidates:
        raise ReferenceSetError(
            f"No reference bundle in {data / 'bundle'}: run `dexterite export bundle` "
            f"or set {BUNDLE_DIR_ENV}"
        )
    return max(candidates)[1]


def _read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReferenceSetError(f"Cannot read {path}") from exc
    if manifest.get("format") != FORMAT or manifest.get("format_version") != FORMAT_VERSION:
        raise ReferenceSetError(
            f"{path}: unsupported format {manifest.get('format')!r} "
            f"version {manifest.get('format_version')!r}, expected {FORMAT} {FORMAT_VERSION}"
        )
    if "embeddings" not in manifest:
        raise ReferenceSetError(
            f"{directory} has no text embeddings: it was exported for the server database only"
        )
    return manifest


def _check_files(directory: Path, embeddings: dict[str, Any]) -> None:
    for name in (EMBEDDINGS_FILE, EMBEDDING_KEYS_FILE):
        expected = embeddings["files"][name]["sha256"]
        if sha256_file(directory / name) != expected:
            raise ReferenceSetError(f"{directory / name}: SHA-256 differs from the manifest")
    revision = embeddings["model"]["revision"]
    if revision != bioclip.REVISION:
        raise ReferenceSetError(
            f"{directory}: text embeddings of model revision {revision}, "
            f"this service runs {bioclip.REVISION}"
        )


def load_reference_set(directory: Path, languages: Sequence[str]) -> ReferenceSet:
    """Load and check the reference set of the bundle in ``directory``."""
    manifest = _read_manifest(directory)
    section = manifest["embeddings"]
    _check_files(directory, section)

    vectors = np.load(directory / EMBEDDINGS_FILE)
    keys = np.load(directory / EMBEDDING_KEYS_FILE)
    expected_shape = (int(section["species"]), int(section["dimensions"]))
    if vectors.shape != expected_shape or keys.shape != (expected_shape[0],):
        raise ReferenceSetError(
            f"{directory}: embeddings of shape {vectors.shape} and {keys.shape[0]} keys, "
            f"the manifest says {expected_shape}"
        )

    taxa = pl.read_csv(
        directory / "taxon.csv.gz",
        columns=["gbif_key", "scientific_name", "identifiable"],
        schema_overrides={"gbif_key": pl.Int64, "identifiable": pl.Boolean},
    ).filter(pl.col("identifiable"))
    order = pl.DataFrame({"gbif_key": keys.astype(np.int64)})
    species = order.join(taxa, on="gbif_key", how="left", maintain_order="left")
    unknown = species["scientific_name"].null_count()
    if unknown or taxa.height != species.height or order["gbif_key"].n_unique() != order.height:
        raise ReferenceSetError(
            f"{directory}: the text embeddings ({order.height} species, {unknown} not "
            f"identifiable) do not match the {taxa.height} identifiable species of taxon.csv.gz"
        )

    names = (
        pl.read_csv(
            directory / "taxon_name.csv.gz",
            columns=["gbif_key", "lang", "name", "is_preferred"],
            schema_overrides={
                "gbif_key": pl.Int64,
                "lang": pl.String,
                "name": pl.String,
                "is_preferred": pl.Boolean,
            },
        )
        .filter(pl.col("is_preferred") & pl.col("lang").is_in(list(languages)))
        .join(order, on="gbif_key", how="semi")
        .select("gbif_key", "lang", "name")
    )
    return ReferenceSet(
        version=str(manifest["version"]),
        embeddings=vectors,
        species=species.select("gbif_key", "scientific_name"),
        names=names,
        logit_scale=float(section["logit_scale"]),
        prompt_style=str(section["prompt_style"]),
    )
