# SPDX-License-Identifier: AGPL-3.0-only
"""Pick reference photos per species from the iNaturalist open data (AWS bucket).

Only the exported files of the open data bucket are read, never the iNaturalist website API.

Selection, per GBIF species:

- research-grade observations, first photo of the observation only;
- photo licensed CC0, CC BY or CC BY-SA (no NC, no ND), longest side at least ``min_side``;
- at most one photo per observer, so the photos show different animals and points of view;
- deterministic: observations are ranked by a seeded hash of their UUID.

``observations.csv.gz`` is too large to hold in memory: it is read in chunks, and the
candidates are cut down to ``per_taxon`` observations per taxon (one per observer, lowest hash
first) every few million rows. The cut keeps the same result as a single pass would.

Output: ``<data>/inat-photos/media.parquet`` (``per_species`` photos at most, with attribution)
and a manifest.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from dexterite_inference.evaluation.inat import (
    BUCKET,
    animal_species,
    match_taxa,
    read_tsv,
    read_tsv_chunks,
)
from dexterite_inference.importer.licenses import INATURALIST
from dexterite_inference.manifest import sha256_file, write_manifest

log = logging.getLogger(__name__)

SOURCE = "inaturalist"
ALLOWED_CODES = tuple(INATURALIST)
SIZE = "medium"
SIZE_PIXELS = 500
DEFAULT_PER_SPECIES = 5
# Observations kept per taxon before reading photos.csv.gz: about one first photo in six has an
# allowed license.
DEFAULT_PER_TAXON = 60
DEFAULT_MIN_SIDE = 500
REDUCE_ROWS = 8_000_000


def reduce_candidates(frame: pl.DataFrame, per_taxon: int) -> pl.DataFrame:
    """Keep, per taxon, the ``per_taxon`` lowest-ranked observations of distinct observers."""
    return (
        frame.sort("_rank")
        .unique(["taxon_id", "observer_id"], keep="first", maintain_order=True)
        .filter(pl.int_range(pl.len()).over("taxon_id") < per_taxon)
    )


def candidate_observations(
    path: Path, taxa: pl.Series, per_taxon: int, seed: int, chunk_bytes: int | None = None
) -> pl.DataFrame:
    columns = ["observation_uuid", "observer_id", "taxon_id", "quality_grade"]
    # Semi joins, not is_in on a list: is_in leaks memory on every chunk (about 20 MB with
    # millions of values), enough to exhaust the machine over a whole export.
    kept = pl.DataFrame({"taxon_id": taxa.cast(pl.Int64)})
    pending: list[pl.DataFrame] = []
    rows = 0
    state = None
    chunks = read_tsv_chunks(path, columns, **({"chunk_bytes": chunk_bytes} if chunk_bytes else {}))
    for i, chunk in enumerate(chunks):
        part = (
            chunk.filter(pl.col("quality_grade") == "research")
            .with_columns(
                pl.col("taxon_id").cast(pl.Int64, strict=False),
                pl.col("observer_id").cast(pl.Int64, strict=False),
            )
            .join(kept, on="taxon_id", how="semi")
            .select(
                "observation_uuid",
                "observer_id",
                "taxon_id",
                pl.col("observation_uuid").hash(seed).alias("_rank"),
            )
        )
        pending.append(part)
        rows += part.height
        if rows >= REDUCE_ROWS:
            state = reduce_candidates(
                pl.concat([*([state] if state is not None else []), *pending]), per_taxon
            )
            pending, rows = [], 0
        if i % 20 == 0:
            log.info("observations.csv.gz: %d chunks read", i + 1)
    frames = [*([state] if state is not None else []), *pending]
    if not frames:
        return pl.DataFrame(
            schema={
                "observation_uuid": pl.String,
                "observer_id": pl.Int64,
                "taxon_id": pl.Int64,
                "_rank": pl.UInt64,
            }
        )
    return reduce_candidates(pl.concat(frames), per_taxon)


def first_photos(
    path: Path, observations: pl.DataFrame, min_side: int, chunk_bytes: int | None = None
) -> pl.DataFrame:
    columns = [
        "photo_id",
        "observation_uuid",
        "extension",
        "license",
        "width",
        "height",
        "position",
    ]
    kept = observations.select("observation_uuid").unique()
    frames = []
    chunks = read_tsv_chunks(path, columns, **({"chunk_bytes": chunk_bytes} if chunk_bytes else {}))
    for i, chunk in enumerate(chunks):
        frames.append(
            chunk.filter((pl.col("position") == "0") & pl.col("license").is_in(ALLOWED_CODES))
            .join(kept, on="observation_uuid", how="semi")
            .with_columns(
                pl.col("photo_id").cast(pl.Int64),
                pl.col("width").cast(pl.Int32, strict=False),
                pl.col("height").cast(pl.Int32, strict=False),
            )
            .filter(pl.max_horizontal("width", "height") >= min_side)
            .drop("position")
        )
        if i % 20 == 0:
            log.info("photos.csv.gz: %d chunks read", i + 1)
    return pl.concat(frames)


def scaled(side: pl.Expr, other: pl.Expr) -> pl.Expr:
    """Side of the ``medium`` size (longest side 500 px, never enlarged)."""
    longest = pl.max_horizontal(side, other)
    return (
        pl.when(longest > SIZE_PIXELS)
        .then((side * SIZE_PIXELS / longest).round(0))
        .otherwise(side)
        .cast(pl.Int32)
    )


def species_media(
    photos: pl.DataFrame,
    observations: pl.DataFrame,
    mapping: pl.DataFrame,
    observers: pl.DataFrame,
    per_species: int,
) -> pl.DataFrame:
    """``per_species`` photos per GBIF species, one per observer, with attribution."""
    return (
        photos.join(observations, on="observation_uuid")
        .join(mapping.select("taxon_id", "gbif_key"), on="taxon_id")
        .sort("_rank")
        .unique(["gbif_key", "observer_id"], keep="first", maintain_order=True)
        .filter(pl.int_range(pl.len()).over("gbif_key") < per_species)
        .join(observers, on="observer_id", how="left")
        .select(
            "gbif_key",
            "photo_id",
            pl.format(
                "{}/photos/{}/{}.{}", pl.lit(BUCKET), "photo_id", pl.lit(SIZE), "extension"
            ).alias("url"),
            pl.format("https://www.inaturalist.org/photos/{}", "photo_id").alias("source_url"),
            pl.coalesce(
                pl.when(pl.col("name").str.strip_chars() != "").then(
                    pl.col("name").str.strip_chars()
                ),
                pl.col("login"),
            ).alias("author"),
            pl.col("license").replace_strict(INATURALIST, return_dtype=pl.String).alias("license"),
            scaled(pl.col("width"), pl.col("height")).alias("width"),
            scaled(pl.col("height"), pl.col("width")).alias("height"),
            "_rank",
        )
        .sort("gbif_key", "_rank")
        .drop("_rank")
    )


def run(
    data: Path,
    snapshot: str,
    min_photos: int = 1,
    per_species: int = DEFAULT_PER_SPECIES,
    per_taxon: int = DEFAULT_PER_TAXON,
    min_side: int = DEFAULT_MIN_SIDE,
    seed: int = 0,
) -> Path:
    from dexterite_inference.bundle import select_species

    raw = data / "raw" / f"inaturalist-{snapshot}"
    out = data / "inat-photos"
    out.mkdir(parents=True, exist_ok=True)

    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet")
    synonym = pl.read_parquet(data / "gbif" / "synonym.parquet", columns=["accepted_key", "name"])
    counts = pl.read_parquet(data / "occurrences" / "species_count.parquet")
    species = select_species(taxon, counts, min_photos)
    inat_taxa = animal_species(
        read_tsv(raw / "taxa.csv.gz", ["taxon_id", "ancestry", "rank", "name", "active"])
    )
    mapping = match_taxa(inat_taxa, taxon, synonym).join(
        species.select("gbif_key"), on="gbif_key", how="semi"
    )
    log.info("iNaturalist species matched to bundle species: %d", mapping.height)

    cache = out / f"observations-{snapshot}-{per_taxon}-{seed}.parquet"
    if not cache.exists():
        candidate_observations(
            raw / "observations.csv.gz", mapping["taxon_id"], per_taxon, seed
        ).write_parquet(cache)
    observations = pl.read_parquet(cache)
    photos = first_photos(raw / "photos.csv.gz", observations, min_side)
    observers = read_tsv(raw / "observers.csv.gz", ["observer_id", "login", "name"]).with_columns(
        pl.col("observer_id").cast(pl.Int64)
    )
    media = species_media(photos, observations, mapping, observers, per_species)
    media.write_parquet(out / "media.parquet")

    per = media.group_by("gbif_key").len()
    write_manifest(
        out,
        "inat-photos",
        source={
            "name": "iNaturalist open data (AWS)",
            "bucket": BUCKET,
            "snapshot": snapshot,
            "files": {
                f: sha256_file(raw / f)
                for f in ("taxa.csv.gz", "observations.csv.gz", "photos.csv.gz", "observers.csv.gz")
            },
        },
        params={
            "min_photos": min_photos,
            "per_species": per_species,
            "per_taxon": per_taxon,
            "min_side": min_side,
            "seed": seed,
            "licenses": list(ALLOWED_CODES),
        },
        counts={
            "species_matched": mapping["gbif_key"].n_unique(),
            "candidate_observations": observations.height,
            "candidate_photos": photos.height,
            "photos": media.height,
            "species_with_photos": per.height,
            "species_by_photo_count": dict(
                per.group_by("len").len(name="species").sort("len").iter_rows()
            ),
            "by_license": dict(media.group_by("license").len().sort("license").iter_rows()),
        },
    )
    return out
