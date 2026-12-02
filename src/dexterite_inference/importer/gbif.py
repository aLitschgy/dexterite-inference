# SPDX-License-Identifier: AGPL-3.0-only
"""Import the animal taxonomy from the GBIF Backbone Taxonomy archive (Darwin Core).

Outputs (in ``<data>/gbif/``):

- ``taxon.parquet``: accepted animal taxa, from kingdom to species, with their direct parent
  among those ranks and the named hierarchy (used for BioCLIP prompts and rank aggregation).
- ``synonym.parquet``: synonyms and infraspecific taxa attached to a kept taxon, used to match
  names coming from elsewhere (iNaturalist).
- ``vernacular.parquet``: EN/FR vernacular names, only those whose source dataset is under an
  accepted license (CC0, CC BY, CC BY-SA). NC datasets and unknown licenses are excluded.
- ``vernacular_sources.parquet``: audit of kept and rejected names per source dataset.
- ``dataset.parquet``: Backbone source datasets (title, license, DOI).
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from dexterite_inference.importer.download import download
from dexterite_inference.manifest import sha256_file, write_manifest

log = logging.getLogger(__name__)

BACKBONE_VERSION = "2023-08-28"
BACKBONE_URL = f"https://hosted-datasets.gbif.org/datasets/backbone/{BACKBONE_VERSION}/backbone.zip"
BACKBONE_SHA256 = "2897887cc7fb6fe27188c5b0fa5ce2b14762b43c61ceecd1e3dfad25083f5770"
BACKBONE_DOI = "10.15468/39omei"
BACKBONE_LICENSE = "CC-BY-4.0"

KINGDOM = "Animalia"
RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")
RANK_LEVEL = {rank: level for level, rank in enumerate(RANKS)}
INFRASPECIFIC_RANKS = ("subspecies", "variety", "form")
DEFAULT_LANGS = ("en", "fr")

TAXON_COLUMNS = (
    "taxonID",
    "datasetID",
    "parentNameUsageID",
    "acceptedNameUsageID",
    "scientificName",
    "scientificNameAuthorship",
    "canonicalName",
    "taxonRank",
    "taxonomicStatus",
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
)
VERNACULAR_COLUMNS = ("taxonID", "vernacularName", "language", "source")

_MAX_ANCESTOR_HOPS = 64

# Source datasets whose language tags cannot be trusted. The mammal family checklists titled
# with a bare family name ("Canidae", "Soricidae", ...) tag French, German and Spanish names as
# English ("Renard roux", "Rotfuchs"), so all their names are rejected.
UNRELIABLE_LANGUAGE_SOURCES = r"^[A-Z][a-z]+idae$"


# --------------------------------------------------------------------------- licenses


def normalize_license(text: str | None) -> str | None:
    """Convert a Creative Commons URL or label into an SPDX-like identifier.

    Returns ``None`` when the license is not recognised: it is then treated as rejected.
    """
    if not text:
        return None
    t = text.lower()
    if "publicdomain/zero" in t or re.search(r"\bcc0\b", t):
        return "CC0-1.0"
    m = re.search(r"licenses/(by(?:-nc)?(?:-sa|-nd)?)/(\d\.\d)", t)
    if m:
        return f"CC-{m.group(1).upper()}-{m.group(2)}"
    m = re.search(r"\bcc[ -](by(?:[ -]nc)?(?:[ -]sa|[ -]nd)?)[ -]?(\d\.\d)?", t)
    if m:
        code = m.group(1).upper().replace(" ", "-")
        return f"CC-{code}-{m.group(2)}" if m.group(2) else f"CC-{code}"
    return None


def is_allowed_license(code: str | None) -> bool:
    """Licenses accepted by the project scope: CC0, CC BY, CC BY-SA (never NC or ND)."""
    if code is None:
        return False
    if code == "CC0-1.0":
        return True
    return code.startswith(("CC-BY-SA", "CC-BY-")) and "-NC" not in code and "-ND" not in code


# --------------------------------------------------------------------------- source datasets


@dataclass(frozen=True)
class SourceDataset:
    key: str
    title: str | None
    license_url: str | None
    license: str | None
    doi: str | None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_eml(key: str, xml_bytes: bytes) -> SourceDataset:
    """Extract title, license and DOI from a source dataset EML record."""
    root = ET.fromstring(xml_bytes)
    dataset = next((el for el in root if _local(el.tag) == "dataset"), root)
    title = doi = license_url = rights_text = None
    for el in dataset:
        name = _local(el.tag)
        if name == "title" and title is None and el.text:
            title = " ".join(el.text.split())
        elif name == "alternateIdentifier" and doi is None and el.text:
            value = el.text.strip()
            if value.startswith("10."):
                doi = value
        elif name == "intellectualRights":
            rights_text = " ".join("".join(el.itertext()).split())
            for sub in el.iter():
                if _local(sub.tag) == "ulink" and sub.get("url"):
                    license_url = sub.get("url")
                    break
    license_code = normalize_license(license_url) or normalize_license(rights_text)
    return SourceDataset(key, title, license_url or rights_text or None, license_code, doi)


def read_source_datasets(archive: zipfile.ZipFile) -> pl.DataFrame:
    rows = []
    for name in archive.namelist():
        if name.startswith("dataset/") and name.endswith(".xml"):
            key = name.removeprefix("dataset/").removesuffix(".xml")
            try:
                rows.append(parse_eml(key, archive.read(name)))
            except ET.ParseError:
                log.warning("Unreadable EML record: %s", name)
                rows.append(SourceDataset(key, None, None, None, None))
    return pl.DataFrame(
        [r.__dict__ for r in rows],
        schema={
            "key": pl.String,
            "title": pl.String,
            "license_url": pl.String,
            "license": pl.String,
            "doi": pl.String,
        },
    ).sort("key")


def licenses_by_title(datasets: pl.DataFrame) -> pl.DataFrame:
    """License per dataset title (vernacular names only cite the source title).

    When several datasets share a title with different licenses, the license is considered
    unknown, hence rejected.
    """
    return (
        datasets.filter(pl.col("title").is_not_null())
        .group_by("title")
        .agg(pl.col("license").unique())
        .select(
            pl.col("title").alias("source"),
            pl.when(pl.col("license").list.len() == 1)
            .then(pl.col("license").list.first())
            .otherwise(None)
            .alias("license"),
        )
    )


# --------------------------------------------------------------------------- TSV reading


def _scan_tsv(path: Path, columns: Iterable[str]) -> pl.LazyFrame:
    # The Backbone declares fieldsEnclosedBy="": quotes are never field delimiters.
    return pl.scan_csv(
        path,
        separator="\t",
        quote_char=None,
        has_header=True,
        infer_schema=False,
        truncate_ragged_lines=True,
    ).select(list(columns))


def extract_members(archive_path: Path, members: Iterable[str], dest: Path) -> dict[str, Path]:
    """Extract archive members, reusing files already extracted with the right size."""
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for member in members:
            info = archive.getinfo(member)
            target = dest / Path(member).name
            if not (target.exists() and target.stat().st_size == info.file_size):
                log.info("Extracting %s", member)
                with archive.open(info) as src, target.open("wb") as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
            out[member] = target
    return out


# --------------------------------------------------------------------------- taxa


def resolve_parents(
    kept_rank: dict[int, str], parent_of: dict[int, int | None]
) -> dict[int, int | None]:
    """For each kept taxon, find the first kept ancestor of a strictly higher rank.

    ``parent_of`` covers every non-synonym taxon of the kingdom, including ranks that are not
    kept (unranked, subgenera...) and doubtful taxa, so that they can be walked through.
    """
    resolved: dict[int, int | None] = {}
    for key, rank in kept_rank.items():
        level = RANK_LEVEL[rank]
        current = parent_of.get(key)
        hops = 0
        while current is not None and hops < _MAX_ANCESTOR_HOPS:
            ancestor_rank = kept_rank.get(current)
            if ancestor_rank is not None and RANK_LEVEL[ancestor_rank] < level:
                break
            current = parent_of.get(current)
            hops += 1
        else:
            current = None
        resolved[key] = current
    return resolved


def build_taxa(taxon_tsv: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build the animal ``taxon`` and ``synonym`` tables from ``Taxon.tsv``."""
    animals = (
        _scan_tsv(taxon_tsv, TAXON_COLUMNS)
        .filter(pl.col("kingdom") == KINGDOM)
        .with_columns(
            pl.col("taxonID").cast(pl.Int64),
            pl.col("parentNameUsageID").cast(pl.Int64, strict=False),
            pl.col("acceptedNameUsageID").cast(pl.Int64, strict=False),
            pl.coalesce(pl.col("canonicalName").replace("", None), pl.col("scientificName")).alias(
                "name"
            ),
            pl.col("taxonomicStatus").str.contains("synonym").alias("is_synonym"),
        )
        .collect()
    )

    non_synonyms = animals.filter(~pl.col("is_synonym"))
    parent_of = dict(
        zip(
            non_synonyms["taxonID"].to_list(),
            non_synonyms["parentNameUsageID"].to_list(),
            strict=True,
        )
    )
    accepted = animals.filter(
        (pl.col("taxonomicStatus") == "accepted") & pl.col("taxonRank").is_in(RANKS)
    )
    kept_rank = dict(
        zip(accepted["taxonID"].to_list(), accepted["taxonRank"].to_list(), strict=True)
    )
    parents = resolve_parents(kept_rank, parent_of)

    taxon = accepted.select(
        pl.col("taxonID").alias("gbif_key"),
        pl.col("taxonID")
        .replace_strict(parents, default=None, return_dtype=pl.Int64)
        .alias("parent_key"),
        pl.col("taxonRank").alias("rank"),
        pl.col("name").alias("scientific_name"),
        pl.col("scientificNameAuthorship").replace("", None).alias("authorship"),
        *(pl.col(r).replace("", None) for r in RANKS[:-1]),
        pl.col("datasetID").replace("", None).alias("dataset_key"),
    ).sort("gbif_key")

    synonyms = animals.filter(
        pl.col("is_synonym") & pl.col("acceptedNameUsageID").is_in(list(kept_rank))
    ).select(
        pl.col("taxonID").alias("gbif_key"),
        pl.col("name"),
        pl.col("taxonRank").alias("rank"),
        pl.col("acceptedNameUsageID").alias("accepted_key"),
        pl.lit("synonym").alias("kind"),
    )

    # Accepted subspecies (and varieties, forms) are attached to their species: the reference
    # data stops at species level, but an observation may be recorded more finely.
    infra = animals.filter(
        (pl.col("taxonomicStatus") == "accepted") & pl.col("taxonRank").is_in(INFRASPECIFIC_RANKS)
    )
    species_keys = {k for k, r in kept_rank.items() if r == "species"}
    species_of = species_ancestors(infra["taxonID"].to_list(), parent_of, species_keys)
    infraspecific = infra.select(
        pl.col("taxonID").alias("gbif_key"),
        pl.col("name"),
        pl.col("taxonRank").alias("rank"),
        pl.col("taxonID")
        .replace_strict(species_of, default=None, return_dtype=pl.Int64)
        .alias("accepted_key"),
        pl.lit("infraspecific").alias("kind"),
    ).filter(pl.col("accepted_key").is_not_null())

    synonym = pl.concat([synonyms, infraspecific]).sort("gbif_key")
    return taxon, synonym


def species_ancestors(
    keys: Iterable[int], parent_of: dict[int, int | None], species_keys: set[int]
) -> dict[int, int | None]:
    """Walk each taxon up to the first kept species among its ancestors."""
    out: dict[int, int | None] = {}
    for key in keys:
        current = parent_of.get(key)
        hops = 0
        while current is not None and current not in species_keys and hops < _MAX_ANCESTOR_HOPS:
            current = parent_of.get(current)
            hops += 1
        out[key] = current if current in species_keys else None
    return out


# --------------------------------------------------------------------------- vernacular names


def build_vernacular(
    vernacular_tsv: Path,
    taxon_keys: Iterable[int],
    source_licenses: pl.DataFrame,
    langs: Iterable[str] = DEFAULT_LANGS,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Vernacular names of kept taxa, filtered by language and by source dataset license.

    Names from sources matching ``UNRELIABLE_LANGUAGE_SOURCES`` are rejected as well.

    Returns ``(kept names, per-source audit)``. The audit lists every source seen, its license,
    how many names were kept or rejected, and the rejection reason.
    """
    keys = pl.LazyFrame({"taxonID": list(taxon_keys)}, schema={"taxonID": pl.Int64})
    names = (
        _scan_tsv(vernacular_tsv, VERNACULAR_COLUMNS)
        .filter(pl.col("language").is_in(list(langs)))
        .with_columns(
            pl.col("taxonID").cast(pl.Int64),
            pl.col("vernacularName").str.strip_chars(),
            pl.col("source").str.strip_chars().replace("", None),
        )
        .filter(pl.col("vernacularName") != "")
        .join(keys, on="taxonID", how="semi")
        .collect()
        .join(source_licenses, on="source", how="left")
    )
    allowed = {code: is_allowed_license(code) for code in names["license"].unique().to_list()}
    license_ok = (
        pl.col("license")
        .replace_strict(allowed, default=False, return_dtype=pl.Boolean)
        .fill_null(False)
    )
    language_ok = ~pl.col("source").fill_null("").str.contains(UNRELIABLE_LANGUAGE_SOURCES)
    names = names.with_columns(
        (license_ok & language_ok).alias("allowed"),
        pl.when(~license_ok)
        .then(pl.lit("license"))
        .when(~language_ok)
        .then(pl.lit("unreliable_language"))
        .otherwise(None)
        .alias("reason"),
    )

    audit = (
        names.group_by("source", "license", "reason")
        .agg(
            pl.col("allowed").sum().alias("kept"),
            (~pl.col("allowed")).sum().alias("rejected"),
        )
        .sort("kept", "rejected", descending=True)
    )

    kept = (
        names.filter(pl.col("allowed"))
        .select(
            pl.col("taxonID").alias("gbif_key"),
            pl.col("language").alias("lang"),
            pl.col("vernacularName").alias("name"),
            pl.col("source"),
            pl.col("license"),
        )
        .sort("gbif_key", "lang", "name", "source")
        .unique(subset=["gbif_key", "lang", "name"], keep="first", maintain_order=True)
    )
    return kept, audit


# --------------------------------------------------------------------------- orchestration


def run(
    data: Path,
    archive: Path | None = None,
    langs: Iterable[str] = DEFAULT_LANGS,
    verify_checksum: bool = True,
) -> Path:
    """Run the whole step and return the output directory."""
    langs = tuple(langs)
    raw = data / "raw" / f"gbif-backbone-{BACKBONE_VERSION}"
    out = data / "gbif"
    out.mkdir(parents=True, exist_ok=True)

    if archive is None:
        archive = raw / "backbone.zip"
        if not archive.exists():
            log.info("Downloading %s", BACKBONE_URL)
            download(BACKBONE_URL, archive, BACKBONE_SHA256 if verify_checksum else None)
    archive_sha256 = sha256_file(archive)
    if verify_checksum and archive_sha256 != BACKBONE_SHA256:
        raise ValueError(
            f"{archive}: SHA-256 {archive_sha256}, expected {BACKBONE_SHA256} "
            f"(Backbone {BACKBONE_VERSION}). Use --no-verify for another version."
        )

    with zipfile.ZipFile(archive) as z:
        datasets = read_source_datasets(z)
    files = extract_members(archive, ("Taxon.tsv", "VernacularName.tsv"), raw)

    log.info("Building taxa")
    taxon, synonym = build_taxa(files["Taxon.tsv"])
    log.info("Building vernacular names")
    vernacular, audit = build_vernacular(
        files["VernacularName.tsv"], taxon["gbif_key"].to_list(), licenses_by_title(datasets), langs
    )

    taxon.write_parquet(out / "taxon.parquet")
    synonym.write_parquet(out / "synonym.parquet")
    vernacular.write_parquet(out / "vernacular.parquet")
    audit.write_parquet(out / "vernacular_sources.parquet")
    datasets.write_parquet(out / "dataset.parquet")

    write_manifest(
        out,
        "gbif",
        source={
            "name": "GBIF Backbone Taxonomy",
            "version": BACKBONE_VERSION,
            "url": BACKBONE_URL,
            "doi": BACKBONE_DOI,
            "license": BACKBONE_LICENSE,
            "sha256": archive_sha256,
        },
        params={"kingdom": KINGDOM, "ranks": list(RANKS), "langs": list(langs)},
        counts={
            "taxon": taxon.height,
            "taxon_by_rank": dict(taxon["rank"].value_counts().iter_rows()),
            "taxon_without_parent": taxon.filter(
                pl.col("parent_key").is_null() & (pl.col("rank") != "kingdom")
            ).height,
            "synonym": synonym.height,
            "vernacular": vernacular.height,
            "vernacular_by_lang": dict(vernacular["lang"].value_counts().iter_rows()),
            "vernacular_rejected": dict(
                audit.filter(pl.col("reason").is_not_null())
                .group_by("reason")
                .agg(pl.col("rejected").sum())
                .sort("reason")
                .iter_rows()
            ),
            "dataset": datasets.height,
        },
    )
    return out
