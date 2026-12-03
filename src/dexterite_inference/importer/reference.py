# SPDX-License-Identifier: AGPL-3.0-only
"""Build the identification reference set: the species an image is compared to.

A species (hybrids excluded) is kept when GBIF holds at least ``min_photos`` photographed human
observations of it (see :mod:`dexterite_inference.importer.occurrences`). The threshold trades
coverage of rare species against confusion between close candidates; it is a setting, measured by
the evaluation.

Each species gets a display ``group`` (birds, mammals, reptiles...). It cannot be read from the
class alone: the 2023 GBIF Backbone has no Reptilia class (Squamata, Testudines, Crocodylia and
Sphenodontia are classes or orders of their own) and most ray-finned fishes have no class.

Output: ``<data>/reference/species.parquet``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from dexterite_inference.manifest import write_manifest

log = logging.getLogger(__name__)

DEFAULT_MIN_PHOTOS = 20
REPTILE_TAXA = ("Squamata", "Testudines", "Crocodylia", "Sphenodontia", "Reptilia")
GROUPS = (
    "birds",
    "mammals",
    "reptiles",
    "amphibians",
    "fishes",
    "insects",
    "arachnids",
    "molluscs",
    "other_invertebrates",
)

TAXONOMY = ("kingdom", "phylum", "class", "order", "family", "genus")
# Hybrid formulas ("Anas acuta x platyrhynchos") are not species a user can be offered.
HYBRID = r"(^| )[x\u00d7]( |$)"


def group_expr() -> pl.Expr:
    """Display group from the named hierarchy (first matching rule wins)."""
    cls, order = pl.col("class"), pl.col("order")
    return (
        pl.when(cls == "Aves")
        .then(pl.lit("birds"))
        .when(cls == "Mammalia")
        .then(pl.lit("mammals"))
        .when(cls.is_in(REPTILE_TAXA) | order.is_in(REPTILE_TAXA))
        .then(pl.lit("reptiles"))
        .when(cls == "Amphibia")
        .then(pl.lit("amphibians"))
        # Remaining chordates: fishes (classed or not), plus a few tunicates and lancelets.
        .when(pl.col("phylum") == "Chordata")
        .then(pl.lit("fishes"))
        .when(cls == "Insecta")
        .then(pl.lit("insects"))
        .when(cls == "Arachnida")
        .then(pl.lit("arachnids"))
        .when(pl.col("phylum") == "Mollusca")
        .then(pl.lit("molluscs"))
        .otherwise(pl.lit("other_invertebrates"))
    )


def build_reference(
    taxon: pl.DataFrame, counts: pl.DataFrame, min_photos: int = DEFAULT_MIN_PHOTOS
) -> pl.DataFrame:
    """Return ``gbif_key, scientific_name, <taxonomy>, group, photo_observations``."""
    return (
        taxon.filter(
            (pl.col("rank") == "species") & ~pl.col("scientific_name").str.contains(HYBRID)
        )
        .join(counts.filter(pl.col("photo_observations") >= min_photos), on="gbif_key")
        .select(
            "gbif_key",
            "scientific_name",
            *TAXONOMY,
            group_expr().alias("group"),
            "photo_observations",
        )
        .sort("photo_observations", "gbif_key", descending=[True, False])
    )


def run(data: Path, min_photos: int = DEFAULT_MIN_PHOTOS) -> Path:
    """Run the step and return the output directory."""
    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet")
    counts = pl.read_parquet(data / "occurrences" / "species_count.parquet")
    reference = build_reference(taxon, counts, min_photos)

    names = pl.read_parquet(data / "names" / "taxon_name.parquet").filter(pl.col("is_preferred"))
    named = names.join(reference.select("gbif_key"), on="gbif_key", how="semi")

    out = data / "reference"
    out.mkdir(parents=True, exist_ok=True)
    reference.write_parquet(out / "species.parquet")
    write_manifest(
        out,
        "reference",
        inputs=["gbif/taxon.parquet", "occurrences/species_count.parquet"],
        params={"min_photos": min_photos},
        counts={
            "species": reference.height,
            "species_by_group": dict(reference.group_by("group").len().sort("group").iter_rows()),
            "species_with_name_by_lang": dict(
                named.group_by("lang").len().sort("lang").iter_rows()
            ),
        },
    )
    return out
