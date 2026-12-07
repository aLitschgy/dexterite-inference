# SPDX-License-Identifier: AGPL-3.0-only
"""Build the evaluation set from the iNaturalist open data (AWS bucket, never the website API).

Selection:

- research-grade observations of animal species, observed on or after ``since`` so they cannot
  be part of BioCLIP 2's training data (TreeOfLife-200M uses a GBIF snapshot of 2024-05-01 and
  EOL pages accessed up to August 2024);
- the first photo of each observation, licensed CC0 or CC BY only;
- iNaturalist taxa matched to GBIF keys on the exact scientific name, then on GBIF synonyms;
  names that match several GBIF species are dropped;
- stratified by display group and continent: at most ``per_stratum`` photos per stratum, at most
  one photo per species and per observer within a stratum;
- every photo is assigned to the ``calibration`` or the ``test`` half (fixed seed).

Outputs in ``<data>/eval/<name>/``: ``photos.parquet`` (with attribution) and a manifest.
"""

from __future__ import annotations

import gzip
import io
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import polars as pl

from dexterite_inference.importer.download import download
from dexterite_inference.importer.reference import group_expr
from dexterite_inference.manifest import sha256_file, write_manifest

log = logging.getLogger(__name__)

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com"
ANIMALIA_ID = 1
ALLOWED_LICENSES = ("CC0", "CC-BY")
DEFAULT_SINCE = "2025-01-01"
DEFAULT_PER_STRATUM = 150
CHUNK_BYTES = 64 * 1024 * 1024
# Observations kept per species before reading photos.csv.gz, to bound memory: the sample
# takes at most one photo per species and stratum, and most photos are not CC0 / CC BY.
DEFAULT_PER_SPECIES = 30
# Random sampling: observations drawn before reading photos.csv.gz (about 1 in 8 has a CC0 or
# CC BY first photo), then photos kept.
DEFAULT_RANDOM_OBSERVATIONS = 60_000
DEFAULT_RANDOM_PHOTOS = 4_000

NATURAL_EARTH_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
    "ne_50m_admin_0_countries.geojson"
)
CONTINENTS = (
    "Africa",
    "Antarctica",
    "Asia",
    "Europe",
    "North America",
    "Oceania",
    "South America",
)


def read_tsv_chunks(
    path: Path, columns: list[str], chunk_bytes: int = CHUNK_BYTES
) -> Iterator[pl.DataFrame]:
    """Stream a gzipped iNaturalist TSV export as DataFrames of whole lines (all strings)."""

    def frame(body: bytes) -> pl.DataFrame:
        return pl.read_csv(
            io.BytesIO(header + body),
            separator="\t",
            quote_char=None,
            columns=columns,
            infer_schema=False,
        )

    with gzip.open(path, "rb") as f:
        header = f.readline()
        rest = b""
        while block := f.read(chunk_bytes):
            data = rest + block
            cut = data.rfind(b"\n") + 1
            if cut == 0:
                rest = data
                continue
            yield frame(data[:cut])
            rest = data[cut:]
        if rest.strip():
            yield frame(rest + b"\n")


def read_tsv(path: Path, columns: list[str]) -> pl.DataFrame:
    return pl.concat(list(read_tsv_chunks(path, columns)))


def animal_species(taxa: pl.DataFrame) -> pl.DataFrame:
    """Active iNaturalist species under Animalia: ``taxon_id, name``."""
    return taxa.filter(
        (pl.col("rank") == "species")
        & (pl.col("active") == "true")
        & pl.col("ancestry").str.contains(rf"(^|/){ANIMALIA_ID}(/|$)")
    ).select(pl.col("taxon_id").cast(pl.Int64), "name")


def match_taxa(inat: pl.DataFrame, taxon: pl.DataFrame, synonym: pl.DataFrame) -> pl.DataFrame:
    """Map iNaturalist taxa to GBIF species keys: ``taxon_id, gbif_key, match``."""
    species = taxon.filter(pl.col("rank") == "species").select(
        "gbif_key", pl.col("scientific_name").alias("name")
    )
    exact = inat.join(species, on="name").with_columns(pl.lit("exact").alias("match"))
    unmatched = inat.join(exact, on="taxon_id", how="anti")
    via_synonym = (
        unmatched.join(
            synonym.select(pl.col("name"), pl.col("accepted_key").alias("gbif_key")), on="name"
        )
        .join(species.select("gbif_key"), on="gbif_key", how="semi")
        .with_columns(pl.lit("synonym").alias("match"))
    )
    matched = pl.concat([exact, via_synonym]).unique(["taxon_id", "gbif_key"])
    # A name that points to several GBIF species is ambiguous: drop it.
    unique = matched.group_by("taxon_id").agg(pl.len()).filter(pl.col("len") == 1)
    return matched.join(unique, on="taxon_id", how="semi").select("taxon_id", "gbif_key", "match")


def filter_observations(
    path: Path, taxa: pl.DataFrame, since: str, progress: Callable[[int], None] | None = None
) -> pl.DataFrame:
    columns = [
        "observation_uuid",
        "observer_id",
        "latitude",
        "longitude",
        "taxon_id",
        "quality_grade",
        "observed_on",
    ]
    keep = taxa.select(pl.col("taxon_id").cast(pl.Int64)).unique()
    frames = []
    for i, chunk in enumerate(read_tsv_chunks(path, columns)):
        frames.append(
            chunk.filter(
                (pl.col("quality_grade") == "research")
                & (pl.col("observed_on") >= since)
                & (pl.col("latitude") != "")
            )
            .with_columns(
                pl.col("taxon_id").cast(pl.Int64, strict=False),
                pl.col("observer_id").cast(pl.Int64, strict=False),
                pl.col("latitude").cast(pl.Float64, strict=False),
                pl.col("longitude").cast(pl.Float64, strict=False),
            )
            .filter(pl.col("latitude").is_not_null())
            # A semi join: is_in on a list leaks memory on every chunk.
            .join(keep, on="taxon_id", how="semi")
            .drop("quality_grade")
        )
        if progress:
            progress(i)
    return pl.concat(frames)


def subsample_per_taxon(observations: pl.DataFrame, per_taxon: int, seed: int) -> pl.DataFrame:
    """Keep at most ``per_taxon`` random observations of each taxon (deterministic)."""
    rng = np.random.default_rng(seed)
    return (
        observations.with_columns(pl.Series("_r", rng.random(observations.height)))
        .filter(pl.col("_r").rank("ordinal").over("taxon_id") <= per_taxon)
        .drop("_r")
    )


def filter_photos(path: Path, observations: pl.DataFrame) -> pl.DataFrame:
    columns = [
        "photo_id",
        "observation_uuid",
        "observer_id",
        "extension",
        "license",
        "width",
        "height",
        "position",
    ]
    keep = observations.select("observation_uuid").unique()
    frames = []
    for i, chunk in enumerate(read_tsv_chunks(path, columns)):
        frames.append(
            chunk.filter((pl.col("position") == "0") & pl.col("license").is_in(ALLOWED_LICENSES))
            .join(keep, on="observation_uuid", how="semi")
            .drop("position", "observer_id")
            .with_columns(
                pl.col("photo_id").cast(pl.Int64),
                pl.col("width").cast(pl.Int32, strict=False),
                pl.col("height").cast(pl.Int32, strict=False),
            )
        )
        if i % 10 == 0:
            log.info("photos.csv.gz: %d chunks read", i + 1)
    return pl.concat(frames)


def continents(latitude: np.ndarray, longitude: np.ndarray, countries_geojson: Path) -> list[str]:
    """Continent of each point: the Natural Earth country containing it, or the nearest one.

    Remote islands that Natural Earth files under "Seven seas (open ocean)" are labelled
    "Other".
    """
    import json

    import shapely

    features = json.loads(countries_geojson.read_text(encoding="utf-8"))["features"]
    geoms = [shapely.geometry.shape(f["geometry"]) for f in features]
    labels = [f["properties"]["CONTINENT"] for f in features]
    labels = [c if c in CONTINENTS else "Other" for c in labels]
    tree = shapely.STRtree(geoms)
    _, nearest = tree.query_nearest(shapely.points(longitude, latitude), all_matches=False)
    return [labels[j] for j in nearest]


def sample(candidates: pl.DataFrame, per_stratum: int, seed: int) -> pl.DataFrame:
    """Stratified sample: one photo per (stratum, species), one per (stratum, observer)."""
    rng = np.random.default_rng(seed)
    shuffled = candidates.with_columns(pl.Series("_r", rng.random(candidates.height))).sort("_r")
    picked = (
        shuffled.unique(["group", "continent", "gbif_key"], keep="first", maintain_order=True)
        .unique(["group", "continent", "observer_id"], keep="first", maintain_order=True)
        .with_columns(pl.int_range(pl.len()).over("group", "continent").alias("_n"))
        .filter(pl.col("_n") < per_stratum)
    )
    split_rng = np.random.default_rng(seed + 1)
    return (
        picked.with_columns(pl.Series("_s", split_rng.random(picked.height)))
        .with_columns(pl.col("_s").rank("ordinal").over("group", "continent").alias("_k"))
        .with_columns(
            pl.when(pl.col("_k") % 2 == 0)
            .then(pl.lit("calibration"))
            .otherwise(pl.lit("test"))
            .alias("split")
        )
        .drop("_r", "_n", "_s", "_k")
        .sort("group", "continent", "photo_id")
    )


def random_sample(candidates: pl.DataFrame, photos: int, seed: int) -> pl.DataFrame:
    """Uniform sample of photos, split in two random halves."""
    picked = candidates.sample(min(photos, candidates.height), seed=seed, shuffle=True)
    split = np.random.default_rng(seed + 1).permutation(picked.height) % 2
    return picked.with_columns(
        pl.Series("split", np.where(split == 0, "calibration", "test"))
    ).sort("group", "continent", "photo_id")


def photo_url(photo_id: int, extension: str, size: str = "medium") -> str:
    return f"{BUCKET}/photos/{photo_id}/{size}.{extension}"


def run(
    data: Path,
    snapshot: str,
    name: str = "inat-2025",
    since: str = DEFAULT_SINCE,
    per_stratum: int = DEFAULT_PER_STRATUM,
    seed: int = 0,
    per_species: int = DEFAULT_PER_SPECIES,
    sampling: str = "stratified",
    random_observations: int = DEFAULT_RANDOM_OBSERVATIONS,
    random_photos: int = DEFAULT_RANDOM_PHOTOS,
) -> Path:
    """Build an evaluation set.

    ``stratified`` (default) balances groups and continents, one photo per species and stratum:
    it measures how the model does across the tree of life, rare species included.
    ``random`` draws observations uniformly: it measures what a user gets on what people
    actually photograph.
    """
    if sampling not in ("stratified", "random"):
        raise ValueError(f"Unknown sampling {sampling!r}")
    raw = data / "raw" / f"inaturalist-{snapshot}"
    out = data / "eval" / name
    out.mkdir(parents=True, exist_ok=True)

    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet")
    synonym = pl.read_parquet(data / "gbif" / "synonym.parquet", columns=["accepted_key", "name"])
    inat_taxa = animal_species(
        read_tsv(raw / "taxa.csv.gz", ["taxon_id", "ancestry", "rank", "name", "active"])
    )
    mapping = match_taxa(inat_taxa, taxon, synonym)
    log.info(
        "iNaturalist animal species: %d, matched to GBIF: %d", inat_taxa.height, mapping.height
    )

    # Shared by every evaluation set of the same snapshot and date.
    observations_cache = data / "eval" / "_cache" / f"observations-{snapshot}-{since}.parquet"
    observations_cache.parent.mkdir(parents=True, exist_ok=True)
    if not observations_cache.exists():
        observations = filter_observations(
            raw / "observations.csv.gz",
            mapping,
            since,
            lambda i: i % 10 == 0 and log.info("observations.csv.gz: %d chunks read", i + 1),
        )
        observations.write_parquet(observations_cache)
    observations = pl.read_parquet(observations_cache)
    eligible_observations = observations.height
    if sampling == "random":
        observations = observations.sample(min(random_observations, observations.height), seed=seed)
    else:
        observations = subsample_per_taxon(observations, per_species, seed)
    log.info("Eligible observations: %d, kept %d", eligible_observations, observations.height)

    photos_cache = out / (
        f"photos_all-random-{random_observations}-{seed}.parquet"
        if sampling == "random"
        else f"photos_all-{per_species}-{seed}.parquet"
    )
    if not photos_cache.exists():
        filter_photos(raw / "photos.csv.gz", observations).write_parquet(photos_cache)
    photos = pl.read_parquet(photos_cache)

    geojson = data / "raw" / "natural-earth" / "ne_50m_admin_0_countries.geojson"
    if not geojson.exists():
        download(NATURAL_EARTH_URL, geojson)

    groups = taxon.select("gbif_key", "scientific_name", group_expr().alias("group"))
    candidates = (
        photos.join(observations, on="observation_uuid")
        .join(mapping, on="taxon_id")
        .join(groups, on="gbif_key")
    )
    candidates = candidates.with_columns(
        pl.Series(
            "continent",
            continents(
                candidates["latitude"].to_numpy(), candidates["longitude"].to_numpy(), geojson
            ),
        )
    )
    observers = read_tsv(raw / "observers.csv.gz", ["observer_id", "login", "name"]).with_columns(
        pl.col("observer_id").cast(pl.Int64)
    )

    if sampling == "random":
        picked = random_sample(candidates, random_photos, seed)
    else:
        picked = sample(candidates, per_stratum, seed)
    picked = picked.join(observers, on="observer_id", how="left")
    picked = picked.with_columns(
        pl.struct("photo_id", "extension")
        .map_elements(lambda r: photo_url(r["photo_id"], r["extension"]), return_dtype=pl.String)
        .alias("url"),
        # iNaturalist attribution format: "(c) Name, some rights reserved (CC-BY)".
        pl.format(
            "(c) {}, {}",
            pl.coalesce(pl.when(pl.col("name") != "").then(pl.col("name")), pl.col("login")),
            pl.when(pl.col("license") == "CC0")
            .then(pl.lit("no rights reserved (CC0)"))
            .otherwise(pl.format("some rights reserved ({})", pl.col("license"))),
        ).alias("attribution"),
    )
    picked.write_parquet(out / "photos.parquet")

    write_manifest(
        out,
        "eval-set",
        source={
            "name": "iNaturalist open data (AWS)",
            "bucket": BUCKET,
            "snapshot": snapshot,
            "files": {
                f: sha256_file(raw / f)
                for f in ("taxa.csv.gz", "observations.csv.gz", "photos.csv.gz", "observers.csv.gz")
            },
            "countries": NATURAL_EARTH_URL,
        },
        params={
            "sampling": sampling,
            "random_observations": random_observations if sampling == "random" else None,
            "since": since,
            "per_stratum": per_stratum,
            "seed": seed,
            "licenses": list(ALLOWED_LICENSES),
        },
        counts={
            "inat_animal_species": inat_taxa.height,
            "inat_species_matched": mapping.height,
            "eligible_observations": eligible_observations,
            "observations_kept": observations.height,
            "eligible_photos": candidates.height,
            "eligible_species": candidates["gbif_key"].n_unique(),
            "photos": picked.height,
            "species": picked["gbif_key"].n_unique(),
            "by_split": dict(picked.group_by("split").len().sort("split").iter_rows()),
            "by_group": dict(picked.group_by("group").len().sort("group").iter_rows()),
            "by_continent": dict(picked.group_by("continent").len().sort("continent").iter_rows()),
        },
    )
    return out
