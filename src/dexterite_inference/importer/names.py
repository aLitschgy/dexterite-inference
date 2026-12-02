# SPDX-License-Identifier: AGPL-3.0-only
"""Merge Wikidata and GBIF vernacular names into the ``taxon_name`` table.

Wikidata is the primary source, GBIF the fallback. Names are deduplicated case-insensitively
per taxon and language; the kept spelling and attribution come from the highest-priority source.

One name per taxon and language is marked ``is_preferred``. Ranking, best first:

1. the name matches the Wikidata label of the item (its curated title in that language);
2. the name is supported by more distinct sources;
3. source priority: Wikidata vernacular name (P1843), Wikidata label, GBIF;
4. alphabetical order, for determinism.

Names that are really scientific names are dropped: Wikidata labels and some vernacular entries
hold misspellings or older combinations of the Latin name ("Lophopodella stuhlmani"). A name is
considered scientific when it matches a synonym of the taxon, or when it looks like a Latin
binomial or trinomial whose similarity to the accepted name (subgenus removed) reaches
``SCIENTIFIC_SIMILARITY``. The threshold was calibrated on the 2026-12-02 import: above 0.85
almost every match is a Latin variant, below it real names appear ("Carangue tille",
"Crocidure fuligineuse", "Lynx roux").

Display rule, applied by the consumers: the name in the UI language, otherwise the scientific
name (never a name borrowed from another language).

Output: ``<data>/names/taxon_name.parquet``.
"""

from __future__ import annotations

import difflib
import logging
from pathlib import Path

import polars as pl

from dexterite_inference.manifest import write_manifest

log = logging.getLogger(__name__)

PRIORITY = {"P1843": 1, "label": 2, "gbif": 3}

COLUMNS = ("gbif_key", "lang", "name", "kind", "source", "license")


LATIN_NAME = r"^[A-Z][a-z-]+( \([A-Z][a-z-]+\))?( [a-z-]+){1,2}$"
SUBGENUS = r" \([^)]*\)"
SCIENTIFIC_SIMILARITY = 0.85


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def drop_scientific_lookalikes(
    candidates: pl.DataFrame, taxon: pl.DataFrame, synonym: pl.DataFrame
) -> pl.DataFrame:
    """Remove candidate names that are spellings of the taxon's scientific name."""
    synonyms = synonym.select(
        pl.col("accepted_key").alias("gbif_key"),
        pl.col("name").str.to_lowercase().alias("folded"),
        pl.lit(True).alias("is_synonym"),
    ).unique(["gbif_key", "folded"])

    scored = candidates.join(
        taxon.select("gbif_key", pl.col("scientific_name").str.to_lowercase().alias("sci")),
        on="gbif_key",
        how="left",
    ).join(synonyms, on=["gbif_key", "folded"], how="left")

    pairs = (
        scored.filter(pl.col("name").str.contains(LATIN_NAME) & pl.col("sci").is_not_null())
        .select(pl.col("folded").str.replace_all(SUBGENUS, "").alias("bare"), "sci")
        .unique()
    )
    pairs = pairs.with_columns(
        pl.struct("bare", "sci")
        .map_elements(lambda r: similarity(r["bare"], r["sci"]), return_dtype=pl.Float64)
        .alias("similarity")
    )
    return (
        scored.with_columns(pl.col("folded").str.replace_all(SUBGENUS, "").alias("bare"))
        .join(pairs, on=["bare", "sci"], how="left")
        .filter(
            ~(
                pl.col("is_synonym").fill_null(False)
                | (pl.col("similarity").fill_null(0.0) >= SCIENTIFIC_SIMILARITY)
            )
        )
        .drop("sci", "is_synonym", "bare", "similarity")
    )


def merge_names(
    wikidata: pl.DataFrame,
    gbif: pl.DataFrame,
    taxon: pl.DataFrame | None = None,
    synonym: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Return ``gbif_key, lang, name, is_preferred, kind, source, license, support``.

    When ``taxon`` (``gbif_key, scientific_name``) and ``synonym`` (``accepted_key, name``) are
    given, names that are spellings of the scientific name are dropped first.
    """
    candidates = pl.concat(
        [
            wikidata.select(COLUMNS),
            gbif.select(
                "gbif_key", "lang", "name", pl.lit("gbif").alias("kind"), "source", "license"
            ),
        ]
    ).with_columns(
        pl.col("name").str.strip_chars().str.replace_all(r"\s+", " "),
        pl.col("kind").replace_strict(PRIORITY, return_dtype=pl.Int8).alias("priority"),
    )
    candidates = candidates.with_columns(pl.col("name").str.to_lowercase().alias("folded"))
    if taxon is not None and synonym is not None:
        candidates = drop_scientific_lookalikes(candidates, taxon, synonym)

    labels = (
        candidates.filter(pl.col("kind") == "label")
        .select("gbif_key", "lang", pl.col("folded").alias("label_folded"))
        .unique(["gbif_key", "lang"], keep="first")
    )

    merged = (
        candidates.sort("priority", "source", "name")
        .group_by("gbif_key", "lang", "folded", maintain_order=True)
        .agg(
            pl.col("name").first(),
            pl.col("kind").first(),
            pl.col("source").first(),
            pl.col("license").first(),
            pl.col("priority").first(),
            pl.struct("kind", "source").n_unique().cast(pl.Int32).alias("support"),
        )
        .join(labels, on=["gbif_key", "lang"], how="left")
        .with_columns(
            (pl.col("folded") == pl.col("label_folded")).fill_null(False).alias("is_label")
        )
        .sort(
            ["gbif_key", "lang", "is_label", "support", "priority", "name"],
            descending=[False, False, True, True, False, False],
        )
        .with_columns((pl.int_range(pl.len()).over("gbif_key", "lang") == 0).alias("is_preferred"))
    )
    return merged.select(
        "gbif_key", "lang", "name", "is_preferred", "kind", "source", "license", "support"
    )


def run(data: Path) -> Path:
    """Run the merge step and return the output directory."""
    out = data / "names"
    out.mkdir(parents=True, exist_ok=True)
    taxon = pl.read_parquet(
        data / "gbif" / "taxon.parquet", columns=["gbif_key", "rank", "scientific_name"]
    )
    synonym = pl.read_parquet(data / "gbif" / "synonym.parquet", columns=["accepted_key", "name"])
    wikidata = pl.read_parquet(data / "wikidata" / "names.parquet")
    gbif = pl.read_parquet(data / "gbif" / "vernacular.parquet")
    names = merge_names(wikidata, gbif, taxon, synonym)
    unfiltered = merge_names(wikidata, gbif)
    names.write_parquet(out / "taxon_name.parquet")

    preferred = names.filter(pl.col("is_preferred")).join(taxon, on="gbif_key")
    species = preferred.filter(pl.col("rank") == "species")
    write_manifest(
        out,
        "names",
        inputs=["gbif/vernacular.parquet", "gbif/synonym.parquet", "wikidata/names.parquet"],
        counts={
            "names": names.height,
            "names_dropped_as_scientific": unfiltered.height - names.height,
            "taxa_with_name_by_lang": dict(
                preferred.group_by("lang").len().sort("lang").iter_rows()
            ),
            "species_with_name_by_lang": dict(
                species.group_by("lang").len().sort("lang").iter_rows()
            ),
            "preferred_by_kind": dict(preferred.group_by("kind").len().sort("kind").iter_rows()),
        },
    )
    return out
