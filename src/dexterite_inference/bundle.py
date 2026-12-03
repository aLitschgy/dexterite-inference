# SPDX-License-Identifier: AGPL-3.0-only
"""Export the reference bundle loaded by ``dexterite-server`` into PostgreSQL.

The bundle is the contract between the import pipeline and the server database: gzipped CSV
files and a manifest, described in ``docs/reference-bundle.md``. The server owns the schema;
this step only writes files.

Taxa: animal species with at least ``min_photos`` photographed human observations on GBIF
(0 keeps every species of the backbone), hybrids excluded, plus all their ancestors up to the
kingdom. It is wider than the identification reference set: a user can check by hand a species
the model is not asked to recognize.

Output: ``<data>/bundle/<version>/``.
"""

from __future__ import annotations

import gzip
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from dexterite_inference import __version__
from dexterite_inference.importer.gbif import BACKBONE_DOI, BACKBONE_LICENSE, BACKBONE_URL, RANKS
from dexterite_inference.importer.reference import HYBRID, TAXONOMY, group_expr
from dexterite_inference.manifest import sha256_file

log = logging.getLogger(__name__)

FORMAT = "dexterite-reference"
FORMAT_VERSION = 1
DEFAULT_MIN_PHOTOS = 1

TAXON_COLUMNS = (
    "gbif_key",
    "parent_key",
    "rank",
    "scientific_name",
    "authorship",
    "wikidata_qid",
    "display_group",
    "photo_observations",
)
NAME_COLUMNS = ("gbif_key", "lang", "name", "is_preferred", "source", "author", "license")
DATASET_COLUMNS = ("source", "title", "role", "license", "doi", "url")

WIKIDATA_SOURCE = "wikidata"
BACKBONE_SOURCE = "GBIF Backbone Taxonomy"
OCCURRENCES_SOURCE = "GBIF.org occurrence counts"
# Display groups are only meaningful below the phylum (a phylum such as Chordata spans several).
GROUPED_RANKS = RANKS[2:]


def _blank_to_null(frame: pl.DataFrame) -> pl.DataFrame:
    """Empty strings become nulls: in the CSV files an empty field always means null."""
    return frame.with_columns(
        pl.when(pl.col(pl.String).str.len_chars() == 0)
        .then(None)
        .otherwise(pl.col(pl.String))
        .name.keep()
    )


def select_taxa(
    taxon: pl.DataFrame,
    counts: pl.DataFrame,
    qids: pl.DataFrame,
    min_photos: int = DEFAULT_MIN_PHOTOS,
) -> pl.DataFrame:
    """Return the bundle taxa (``TAXON_COLUMNS``), parents before children.

    ``photo_observations`` of a higher taxon is the sum over its species in the bundle.
    """
    species = (
        taxon.filter(
            (pl.col("rank") == "species") & ~pl.col("scientific_name").str.contains(HYBRID)
        )
        .join(counts, on="gbif_key", how="left")
        .with_columns(pl.col("photo_observations").fill_null(0))
        .filter(pl.col("photo_observations") >= min_photos)
    )

    kept = species.select("gbif_key", "parent_key", "photo_observations")
    level = kept
    while level.height > 0:
        parents = (
            level.filter(pl.col("parent_key").is_not_null())
            .group_by(pl.col("parent_key").alias("gbif_key"))
            .agg(pl.col("photo_observations").sum())
        )
        parents = parents.join(taxon.select("gbif_key", "parent_key"), on="gbif_key")
        kept = pl.concat([kept, parents.select(kept.columns)])
        level = parents
    # A higher taxon reached through several paths gets one row per path: each species is
    # counted once along its own path, so the sum is exact.
    kept = kept.group_by("gbif_key").agg(
        pl.col("parent_key").first(), pl.col("photo_observations").sum()
    )

    rank_order = {rank: index for index, rank in enumerate(RANKS)}
    frame = (
        taxon.select("gbif_key", "rank", "scientific_name", "authorship", *TAXONOMY)
        .join(kept, on="gbif_key")
        .join(
            qids.select("gbif_key", pl.col("qid").alias("wikidata_qid")), on="gbif_key", how="left"
        )
        .with_columns(
            pl.when(pl.col("rank").is_in(GROUPED_RANKS))
            .then(group_expr())
            .otherwise(None)
            .alias("display_group"),
            pl.col("rank").replace_strict(rank_order, return_dtype=pl.Int8).alias("_level"),
        )
        .sort("_level", "gbif_key")
        .select(TAXON_COLUMNS)
    )
    return _blank_to_null(frame)


def select_names(names: pl.DataFrame, taxa: pl.DataFrame) -> pl.DataFrame:
    """Return the names of the bundle taxa (``NAME_COLUMNS``)."""
    frame = (
        names.join(taxa.select("gbif_key"), on="gbif_key", how="semi")
        .with_columns(pl.lit(None, dtype=pl.String).alias("author"))
        .sort(
            "gbif_key",
            "lang",
            pl.col("is_preferred"),
            "name",
            descending=[False, False, True, False],
        )
        .select(NAME_COLUMNS)
    )
    return _blank_to_null(frame)


def select_datasets(names: pl.DataFrame, datasets: pl.DataFrame) -> pl.DataFrame:
    """Return the credited datasets (``DATASET_COLUMNS``): taxonomy, counts and name sources.

    ``source`` is the value used in ``taxon_name.source``. A GBIF name source is matched on its
    dataset title; when several datasets share a title, the one with the license of the names
    and the smallest key is kept.
    """
    used = names.select("source", "license").unique()
    gbif_sources = (
        used.filter(pl.col("source") != WIKIDATA_SOURCE)
        .join(
            datasets.select(
                "key", pl.col("title").alias("source"), pl.col("license").alias("ds"), "doi"
            ),
            on="source",
            how="left",
        )
        .sort("source", pl.col("ds") != pl.col("license"), "key")
        .group_by("source", maintain_order=True)
        .first()
        .select(
            "source",
            pl.col("source").alias("title"),
            pl.lit("names").alias("role"),
            "license",
            "doi",
            pl.when(pl.col("key").is_not_null())
            .then(pl.format("https://www.gbif.org/dataset/{}", pl.col("key")))
            .alias("url"),
        )
    )
    fixed = pl.DataFrame(
        [
            {
                "source": BACKBONE_SOURCE,
                "title": BACKBONE_SOURCE,
                "role": "taxonomy",
                "license": BACKBONE_LICENSE,
                "doi": BACKBONE_DOI,
                "url": BACKBONE_URL,
            },
            {
                "source": OCCURRENCES_SOURCE,
                "title": "GBIF.org occurrence search: photographed human observations per species",
                "role": "counts",
                # Counts only, no record is redistributed.
                "license": None,
                "doi": None,
                "url": "https://www.gbif.org/occurrence/search",
            },
            {
                "source": WIKIDATA_SOURCE,
                "title": "Wikidata",
                "role": "names",
                "license": "CC0-1.0",
                "doi": None,
                "url": "https://www.wikidata.org",
            },
        ],
        schema={column: pl.String for column in DATASET_COLUMNS},
    )
    if WIKIDATA_SOURCE not in used["source"].to_list():
        fixed = fixed.filter(pl.col("source") != WIKIDATA_SOURCE)
    return _blank_to_null(pl.concat([fixed, gbif_sources.select(DATASET_COLUMNS)]))


def write_csv_gz(frame: pl.DataFrame, path: Path) -> None:
    """Write a gzipped CSV (header, RFC 4180 quoting, empty field = null), byte-reproducible."""
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as gz:
        frame.write_csv(gz, include_header=True, null_value="")


def _manifest_source(data: Path, step: str) -> dict[str, Any]:
    manifest = json.loads((data / step / "manifest.json").read_text(encoding="utf-8"))
    return manifest["source"]


def run(data: Path, version: str | None = None, min_photos: int = DEFAULT_MIN_PHOTOS) -> Path:
    """Run the step and return the bundle directory."""
    version = version or datetime.now(UTC).strftime("%Y-%m-%d")
    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet")
    counts = pl.read_parquet(data / "occurrences" / "species_count.parquet")
    qids = pl.read_parquet(data / "wikidata" / "taxon_qid.parquet")
    names = pl.read_parquet(data / "names" / "taxon_name.parquet")
    datasets = pl.read_parquet(data / "gbif" / "dataset.parquet")

    taxa = select_taxa(taxon, counts, qids, min_photos)
    bundle_names = select_names(names, taxa)
    bundle_datasets = select_datasets(bundle_names, datasets)

    out = data / "bundle" / version
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for name, frame in (
        ("taxon.csv.gz", taxa),
        ("taxon_name.csv.gz", bundle_names),
        ("dataset.csv.gz", bundle_datasets),
    ):
        path = out / name
        write_csv_gz(frame, path)
        files[name] = {"sha256": sha256_file(path), "rows": frame.height, "columns": frame.columns}

    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "version": version,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "sources": {
            "gbif": _manifest_source(data, "gbif"),
            "wikidata": _manifest_source(data, "wikidata"),
            "occurrences": _manifest_source(data, "occurrences"),
        },
        "params": {"min_photos": min_photos},
        "files": files,
        "counts": {
            "taxa_by_rank": dict(taxa.group_by("rank").len().sort("rank").iter_rows()),
            "species_by_group": dict(
                taxa.filter(pl.col("rank") == "species")
                .group_by("display_group")
                .len()
                .sort("display_group")
                .iter_rows()
            ),
            "names_by_lang": dict(bundle_names.group_by("lang").len().sort("lang").iter_rows()),
            "datasets": bundle_datasets.height,
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log.info("Reference bundle %s: %d taxa, %d names", out, taxa.height, bundle_names.height)
    return out
