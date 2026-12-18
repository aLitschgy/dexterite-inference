# SPDX-License-Identifier: AGPL-3.0-only
"""Export the reference bundle loaded by ``dexterite-server`` into PostgreSQL.

The bundle is the contract between the import pipeline and the server database: gzipped CSV
files and a manifest, described in ``docs/reference-bundle.md``. The server owns the schema;
this step only writes files.

Taxa: animal species with at least ``min_photos`` photographed human observations on GBIF
(0 keeps every species of the backbone), hybrids excluded, plus all their ancestors up to the
kingdom. It is wider than the identification reference set: a user can check by hand a species
the model is not asked to recognize. ``identifiable`` marks the species of the reference set
(``reference/species.parquet``), the only ones the inference service can propose.

Media (format 2): up to ``media_per_species`` reference photos per species, the Wikimedia
Commons photo first (see :mod:`dexterite_inference.importer.commons`), then iNaturalist open
data photos (:mod:`dexterite_inference.importer.inat_photos`). Only URLs and attribution are
exported, never the images.

Text embeddings: the BioCLIP 2 embeddings of the identifiable species, computed by ``dexterite
model embed``, are copied next to the CSV files and described in the ``embeddings`` section of
the manifest. They are read by the inference service only; the server loads the files listed in
``files``. The export refuses embeddings of another model revision, of other species or computed
from older inputs, so that the species in the database and those the service proposes match.

Output: ``<data>/bundle/<version>/``.
"""

from __future__ import annotations

import gzip
import json
import logging
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from dexterite_inference import __version__
from dexterite_inference.importer.gbif import BACKBONE_DOI, BACKBONE_LICENSE, BACKBONE_URL, RANKS
from dexterite_inference.importer.reference import HYBRID, TAXONOMY, group_expr
from dexterite_inference.manifest import sha256_file
from dexterite_inference.model import bioclip
from dexterite_inference.model.export import DEFAULT_PROMPT_STYLE, EMBED_INPUTS
from dexterite_inference.service.reference_set import (
    EMBEDDING_KEYS_FILE,
    EMBEDDINGS_FILE,
    FORMAT,
    FORMAT_VERSION,
)

log = logging.getLogger(__name__)

DEFAULT_MIN_PHOTOS = 1
DEFAULT_MEDIA_PER_SPECIES = 5

TAXON_COLUMNS = (
    "gbif_key",
    "parent_key",
    "rank",
    "scientific_name",
    "authorship",
    "wikidata_qid",
    "display_group",
    "photo_observations",
    "identifiable",
)
NAME_COLUMNS = ("gbif_key", "lang", "name", "is_preferred", "source", "author", "license")
DATASET_COLUMNS = ("source", "title", "role", "license", "doi", "url")
MEDIA_COLUMNS = (
    "gbif_key",
    "position",
    "source",
    "url",
    "source_url",
    "author",
    "license",
    "width",
    "height",
)

WIKIDATA_SOURCE = "wikidata"
BACKBONE_SOURCE = "GBIF Backbone Taxonomy"
OCCURRENCES_SOURCE = "GBIF.org occurrence counts"
COMMONS_SOURCE = "wikimedia-commons"
INATURALIST_SOURCE = "inaturalist"
MEDIA_DATASETS = (
    {
        "source": COMMONS_SOURCE,
        "title": "Wikimedia Commons",
        "role": "media",
        # Per file: see taxon_media.license.
        "license": None,
        "doi": None,
        "url": "https://commons.wikimedia.org",
    },
    {
        "source": INATURALIST_SOURCE,
        "title": "iNaturalist Licensed Observation Images (open data)",
        "role": "media",
        "license": None,
        "doi": None,
        "url": "https://registry.opendata.aws/inaturalist-open-data/",
    },
)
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


def select_species(
    taxon: pl.DataFrame, counts: pl.DataFrame, min_photos: int = DEFAULT_MIN_PHOTOS
) -> pl.DataFrame:
    """Species of the bundle: ``gbif_key, parent_key, photo_observations``, hybrids excluded."""
    return (
        taxon.filter(
            (pl.col("rank") == "species") & ~pl.col("scientific_name").str.contains(HYBRID)
        )
        .join(counts, on="gbif_key", how="left")
        .with_columns(pl.col("photo_observations").fill_null(0))
        .filter(pl.col("photo_observations") >= min_photos)
        .select("gbif_key", "parent_key", "photo_observations")
    )


def select_taxa(
    taxon: pl.DataFrame,
    counts: pl.DataFrame,
    qids: pl.DataFrame,
    min_photos: int = DEFAULT_MIN_PHOTOS,
    identifiable: pl.Series | None = None,
) -> pl.DataFrame:
    """Return the bundle taxa (``TAXON_COLUMNS``), parents before children.

    ``photo_observations`` of a higher taxon is the sum over its species in the bundle.
    ``identifiable`` holds the keys of the identification reference set.
    """
    species = select_species(taxon, counts, min_photos)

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
            (
                pl.col("gbif_key").is_in(identifiable.implode())
                if identifiable is not None
                else pl.lit(False)
            ).alias("identifiable"),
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


def select_media(
    commons: pl.DataFrame,
    inaturalist: pl.DataFrame,
    taxa: pl.DataFrame,
    per_species: int = DEFAULT_MEDIA_PER_SPECIES,
) -> pl.DataFrame:
    """Return the reference photos of the bundle species (``MEDIA_COLUMNS``).

    Per species: the Commons photo first, then the iNaturalist photos in their own order;
    ``position`` counts from 0.
    """
    columns = [c for c in MEDIA_COLUMNS if c not in ("position", "source")]
    frames = [
        frame.select(columns).with_columns(
            pl.lit(source).alias("source"),
            pl.lit(priority, dtype=pl.Int8).alias("_priority"),
            pl.int_range(pl.len()).over("gbif_key").alias("_order"),
        )
        for priority, (source, frame) in enumerate(
            ((COMMONS_SOURCE, commons), (INATURALIST_SOURCE, inaturalist))
        )
    ]
    species = taxa.filter(pl.col("rank") == "species").select("gbif_key")
    frame = (
        pl.concat(frames, how="vertical_relaxed")
        .join(species, on="gbif_key", how="semi")
        .unique(["gbif_key", "url"], keep="first", maintain_order=True)
        .sort("gbif_key", "_priority", "_order")
        .with_columns(pl.int_range(pl.len()).over("gbif_key").cast(pl.Int32).alias("position"))
        .filter(pl.col("position") < per_species)
        .with_columns(pl.col("width", "height").cast(pl.Int32))
        .select(MEDIA_COLUMNS)
    )
    return _blank_to_null(frame)


def select_datasets(
    names: pl.DataFrame, datasets: pl.DataFrame, media: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Return the credited datasets (``DATASET_COLUMNS``): taxonomy, counts, name and media
    sources.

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
    media_sources = set() if media is None else set(media["source"].unique().to_list())
    media_rows = pl.DataFrame(
        [row for row in MEDIA_DATASETS if row["source"] in media_sources],
        schema={column: pl.String for column in DATASET_COLUMNS},
    )
    return _blank_to_null(pl.concat([fixed, gbif_sources.select(DATASET_COLUMNS), media_rows]))


def write_csv_gz(frame: pl.DataFrame, path: Path) -> None:
    """Write a gzipped CSV (header, RFC 4180 quoting, empty field = null), byte-reproducible."""
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as gz:
        frame.write_csv(gz, include_header=True, null_value="")


def _manifest_source(data: Path, step: str) -> dict[str, Any]:
    manifest = json.loads((data / step / "manifest.json").read_text(encoding="utf-8"))
    return manifest["source"]


def _manifest_params(data: Path, step: str) -> dict[str, Any]:
    manifest = json.loads((data / step / "manifest.json").read_text(encoding="utf-8"))
    return {"params": manifest.get("params", {})}


def _species_by_media_count(taxa: pl.DataFrame, media: pl.DataFrame) -> dict[str, int]:
    """Number of species with 0, 1, ... photos, split identifiable / other."""
    per = (
        taxa.filter(pl.col("rank") == "species")
        .select("gbif_key", "identifiable")
        .join(media.group_by("gbif_key").len(), on="gbif_key", how="left")
        .with_columns(pl.col("len").fill_null(0))
    )
    return {
        f"{'identifiable' if identifiable else 'other'}/{photos}": n
        for identifiable, photos, n in per.group_by("identifiable", "len")
        .len(name="n")
        .sort("identifiable", "len", descending=[True, False])
        .rows()
    }


def _read_media(data: Path, step: str) -> pl.DataFrame | None:
    path = data / step / "media.parquet"
    if not path.exists():
        log.warning("No %s: the bundle has no photos from that source", path)
        return None
    return pl.read_parquet(path)


class EmbeddingsError(ValueError):
    """The text embeddings do not match the bundle."""


@dataclass(frozen=True)
class _Embeddings:
    source: Path
    keys: np.ndarray
    section: dict[str, Any]


def check_embeddings(data: Path, style: str, identifiable: pl.Series) -> _Embeddings:
    """Check the embeddings of ``style`` against the model, the inputs and the identifiable species.

    Raises :class:`EmbeddingsError`, which tells to run ``dexterite model embed`` again.
    """
    source = data / "embeddings" / style
    rerun = f"run `dexterite model embed --style {style}`"
    path = source / "manifest.json"
    if not path.exists():
        raise EmbeddingsError(f"No text embeddings in {source}: {rerun} first")
    manifest = json.loads(path.read_text(encoding="utf-8"))

    revision = manifest["model"]["revision"]
    if revision != bioclip.REVISION:
        raise EmbeddingsError(
            f"Text embeddings of model revision {revision}, expected {bioclip.REVISION}: {rerun}"
        )
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or any(
        (inputs.get(name) or {}).get("sha256") != sha256_file(data / name) for name in EMBED_INPUTS
    ):
        raise EmbeddingsError(
            f"Text embeddings computed from older inputs ({', '.join(EMBED_INPUTS)}): {rerun}"
        )
    vectors_path = source / "text_embeddings.npy"
    if sha256_file(vectors_path) != manifest["files"]["text_embeddings.npy"]["sha256"]:
        raise EmbeddingsError(f"{vectors_path} does not match its manifest: {rerun}")

    keys = pl.read_parquet(source / "species.parquet").sort("row")["gbif_key"]
    vectors = np.load(vectors_path, mmap_mode="r")
    if vectors.ndim != 2 or vectors.shape[0] != keys.len():
        raise EmbeddingsError(
            f"{vectors_path} has shape {vectors.shape} for {keys.len()} species: {rerun}"
        )
    expected = set(identifiable.to_list())
    if keys.n_unique() != keys.len() or set(keys.to_list()) != expected:
        missing, extra = len(expected - set(keys.to_list())), len(set(keys.to_list()) - expected)
        raise EmbeddingsError(
            f"Text embeddings do not cover exactly the identifiable species ({missing} missing, "
            f"{extra} not identifiable, {keys.len() - keys.n_unique()} duplicated): {rerun}"
        )
    params = manifest["params"]
    return _Embeddings(
        source=source,
        keys=keys.to_numpy().astype(np.int64),
        section={
            "model": {"name": manifest["model"]["name"], "revision": revision},
            "prompt_style": style,
            "dtype": str(vectors.dtype),
            "dimensions": int(vectors.shape[1]),
            "normalized": bool(params["normalized"]),
            "logit_scale": float(params["logit_scale"]),
            "species": int(keys.len()),
        },
    )


def write_embeddings(embeddings: _Embeddings, out: Path) -> dict[str, Any]:
    """Copy the checked embeddings into the bundle; return the manifest section."""
    shutil.copyfile(embeddings.source / "text_embeddings.npy", out / EMBEDDINGS_FILE)
    np.save(out / EMBEDDING_KEYS_FILE, embeddings.keys)
    return {
        **embeddings.section,
        "files": {
            name: {"sha256": sha256_file(out / name)}
            for name in (EMBEDDINGS_FILE, EMBEDDING_KEYS_FILE)
        },
    }


def run(
    data: Path,
    version: str | None = None,
    min_photos: int = DEFAULT_MIN_PHOTOS,
    media_per_species: int = DEFAULT_MEDIA_PER_SPECIES,
    prompt_style: str = DEFAULT_PROMPT_STYLE,
    embeddings: bool = True,
) -> Path:
    """Run the step and return the bundle directory.

    Needs the import steps gbif, wikidata, names, occurrences and reference, and the text
    embeddings of ``prompt_style`` unless ``embeddings`` is false (a bundle for the server
    database only, which the inference service refuses); commons and inat-photos are optional
    (a source that was not imported gives no photo).
    """
    version = version or datetime.now(UTC).strftime("%Y-%m-%d")
    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet")
    counts = pl.read_parquet(data / "occurrences" / "species_count.parquet")
    qids = pl.read_parquet(data / "wikidata" / "taxon_qid.parquet")
    names = pl.read_parquet(data / "names" / "taxon_name.parquet")
    datasets = pl.read_parquet(data / "gbif" / "dataset.parquet")
    reference = pl.read_parquet(data / "reference" / "species.parquet", columns=["gbif_key"])
    empty_media = pl.DataFrame(
        schema={
            "gbif_key": pl.Int64,
            "url": pl.String,
            "source_url": pl.String,
            "author": pl.String,
            "license": pl.String,
            "width": pl.Int32,
            "height": pl.Int32,
        }
    )
    media_steps = {
        "commons": _read_media(data, "commons"),
        "inat-photos": _read_media(data, "inat-photos"),
    }

    taxa = select_taxa(taxon, counts, qids, min_photos, reference["gbif_key"])
    # Checked against the column the service reads, before any file is written.
    identifiable = taxa.filter(pl.col("identifiable"))["gbif_key"]
    checked = check_embeddings(data, prompt_style, identifiable) if embeddings else None
    bundle_names = select_names(names, taxa)
    bundle_media = select_media(
        media_steps["commons"] if media_steps["commons"] is not None else empty_media,
        media_steps["inat-photos"] if media_steps["inat-photos"] is not None else empty_media,
        taxa,
        media_per_species,
    )
    bundle_datasets = select_datasets(bundle_names, datasets, bundle_media)

    out = data / "bundle" / version
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for name, frame in (
        ("taxon.csv.gz", taxa),
        ("taxon_name.csv.gz", bundle_names),
        ("taxon_media.csv.gz", bundle_media),
        ("dataset.csv.gz", bundle_datasets),
    ):
        path = out / name
        write_csv_gz(frame, path)
        files[name] = {"sha256": sha256_file(path), "rows": frame.height, "columns": frame.columns}
    if checked is not None:
        embeddings_section = write_embeddings(checked, out)
    else:
        for name in (EMBEDDINGS_FILE, EMBEDDING_KEYS_FILE):
            (out / name).unlink(missing_ok=True)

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
            "reference": _manifest_params(data, "reference"),
            **{
                step: _manifest_source(data, step)
                for step, frame in media_steps.items()
                if frame is not None
            },
        },
        "params": {"min_photos": min_photos, "media_per_species": media_per_species},
        "files": files,
        **({"embeddings": embeddings_section} if checked is not None else {}),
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
            "identifiable_species": taxa["identifiable"].sum(),
            "media_by_source": dict(
                bundle_media.group_by("source").len().sort("source").iter_rows()
            ),
            "species_by_media_count": _species_by_media_count(taxa, bundle_media),
            "datasets": bundle_datasets.height,
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log.info(
        "Reference bundle %s: %d taxa, %d names, %d photos",
        out,
        taxa.height,
        bundle_names.height,
        bundle_media.height,
    )
    return out
