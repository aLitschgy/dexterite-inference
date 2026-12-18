# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dexterite_inference import bundle
from dexterite_inference.manifest import sha256_file
from dexterite_inference.model import bioclip
from dexterite_inference.model.export import save_embeddings

# key, parent, rank, name, class, order, genus
TAXA = [
    (1, None, "kingdom", "Animalia", None, None, None),
    (10, 1, "phylum", "Chordata", None, None, None),
    (20, 10, "class", "Aves", "Aves", None, None),
    (30, 20, "order", "Piciformes", "Aves", "Piciformes", None),
    (40, 30, "family", "Picidae", "Aves", "Piciformes", None),
    (50, 40, "genus", "Dendrocopos", "Aves", "Piciformes", "Dendrocopos"),
    (51, 40, "genus", "Picus", "Aves", "Piciformes", "Picus"),
    (60, 50, "species", "Dendrocopos major", "Aves", "Piciformes", "Dendrocopos"),
    (61, 50, "species", "Dendrocopos minor", "Aves", "Piciformes", "Dendrocopos"),
    (62, 51, "species", "Picus viridis", "Aves", "Piciformes", "Picus"),
    (63, 50, "species", "Dendrocopos major x minor", "Aves", "Piciformes", "Dendrocopos"),
    # A species attached to the family directly (missing genus in the backbone).
    (64, 40, "species", "Picidae incertae", "Aves", "Piciformes", None),
    (70, 10, "class", "Mammalia", "Mammalia", None, None),
]
COUNTS = {60: 500, 61: 30, 62: 0, 63: 12, 64: 5}


def _taxon() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "gbif_key": key,
                "parent_key": parent,
                "rank": rank,
                "scientific_name": name,
                "authorship": "(Linnaeus, 1758)" if key == 60 else "",
                "kingdom": "Animalia",
                "phylum": None if rank == "kingdom" else "Chordata",
                "class": cls,
                "order": order,
                "family": "Picidae" if order else None,
                "genus": genus,
                "dataset_key": "d7dddbf4",
            }
            for key, parent, rank, name, cls, order, genus in TAXA
        ],
        schema_overrides={"parent_key": pl.Int64},
    )


def _counts() -> pl.DataFrame:
    return pl.DataFrame(
        {"gbif_key": list(COUNTS), "photo_observations": list(COUNTS.values())}
    ).filter(pl.col("photo_observations") > 0)


def _qids() -> pl.DataFrame:
    return pl.DataFrame({"gbif_key": [60, 61], "qid": ["Q25334", "Q25334"], "candidates": [1, 1]})


def _names() -> pl.DataFrame:
    rows = [
        (60, "fr", "Pic épeiche", True, "wikidata", "CC0-1.0"),
        (60, "en", "Great Spotted Woodpecker", True, "wikidata", "CC0-1.0"),
        (60, "en", "Pied woodpecker", False, "The Clements Checklist", "CC-BY-4.0"),
        (62, "fr", "Pic vert", True, "wikidata", "CC0-1.0"),
        (70, "fr", "Mammifères", True, "Catalogue of Life Checklist", "CC-BY-4.0"),
    ]
    return pl.DataFrame(
        [
            {
                "gbif_key": k,
                "lang": lang,
                "name": name,
                "is_preferred": preferred,
                "kind": "P1843",
                "source": source,
                "license": license,
                "support": 1,
            }
            for k, lang, name, preferred, source, license in rows
        ]
    )


def _datasets() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "key": ["b-clements", "a-clements-nc", "c-col"],
            "title": ["The Clements Checklist", "The Clements Checklist", "Other"],
            "license_url": [None, None, None],
            "license": ["CC-BY-4.0", "CC-BY-NC-4.0", "CC0-1.0"],
            "doi": ["10.1/clements", "10.1/nc", None],
        }
    )


def test_taxa_keep_observed_species_and_their_ancestors() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), min_photos=1)
    assert taxa.columns == list(bundle.TAXON_COLUMNS)
    # Hybrids and unobserved species are dropped, and with them Picus and Mammalia.
    assert taxa["gbif_key"].to_list() == [1, 10, 20, 30, 40, 50, 60, 61, 64]
    by_key = {row["gbif_key"]: row for row in taxa.iter_rows(named=True)}
    assert by_key[1]["photo_observations"] == 535
    assert by_key[40]["photo_observations"] == 535
    assert by_key[50]["photo_observations"] == 530
    assert by_key[61]["photo_observations"] == 30
    assert by_key[60]["authorship"] == "(Linnaeus, 1758)"
    assert by_key[61]["authorship"] is None
    assert by_key[60]["wikidata_qid"] == by_key[61]["wikidata_qid"] == "Q25334"
    assert by_key[10]["display_group"] is None
    assert by_key[20]["display_group"] == by_key[60]["display_group"] == "birds"


def test_parents_come_before_children() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), min_photos=0)
    seen: set[int] = set()
    for key, parent in taxa.select("gbif_key", "parent_key").iter_rows():
        assert parent is None or parent in seen
        seen.add(key)
    assert 62 in seen and 63 not in seen


def test_min_photos_threshold() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), min_photos=100)
    assert taxa.filter(pl.col("rank") == "species")["gbif_key"].to_list() == [60]


def test_names_follow_the_taxa() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), min_photos=1)
    names = bundle.select_names(_names(), taxa)
    assert names.columns == list(bundle.NAME_COLUMNS)
    assert names["gbif_key"].unique().to_list() == [60]
    assert names["author"].null_count() == names.height


def test_datasets_credit_every_name_source() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), min_photos=1)
    datasets = bundle.select_datasets(bundle.select_names(_names(), taxa), _datasets())
    rows = {row["source"]: row for row in datasets.iter_rows(named=True)}
    assert set(rows) == {
        bundle.BACKBONE_SOURCE,
        bundle.OCCURRENCES_SOURCE,
        "wikidata",
        "The Clements Checklist",
    }
    clements = rows["The Clements Checklist"]
    # Same title twice: the dataset with the license of the names wins.
    assert clements["doi"] == "10.1/clements"
    assert clements["url"] == "https://www.gbif.org/dataset/b-clements"
    assert rows[bundle.BACKBONE_SOURCE]["license"] == "CC-BY-4.0"


def _media(source: str) -> pl.DataFrame:
    if source == "commons":
        rows = [(60, "https://upload.wikimedia.org/a.jpg", "Martin", "CC-BY-SA-3.0")]
    else:
        rows = [
            (60, "https://inat/1/medium.jpg", "Ana", "CC-BY-4.0"),
            (60, "https://inat/2/medium.jpg", "Bo", "CC0-1.0"),
            (60, "https://inat/3/medium.jpg", "Cy", "CC-BY-SA-4.0"),
            (61, "https://inat/4/medium.jpg", "Di", "CC-BY-4.0"),
            # Not a bundle species (hybrid).
            (63, "https://inat/5/medium.jpg", "Ed", "CC-BY-4.0"),
        ]
    return pl.DataFrame(
        [
            {
                "gbif_key": key,
                "url": url,
                "source_url": url + ".html",
                "author": author,
                "license": license,
                "width": 500,
                "height": 375,
            }
            for key, url, author, license in rows
        ],
        schema_overrides={"width": pl.Int32, "height": pl.Int32},
    )


def test_media_put_commons_first_and_cap_per_species() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), min_photos=1)
    media = bundle.select_media(_media("commons"), _media("inat"), taxa, per_species=3)
    assert media.columns == list(bundle.MEDIA_COLUMNS)
    rows = media.select("gbif_key", "position", "source", "author").rows()
    assert rows == [
        (60, 0, "wikimedia-commons", "Martin"),
        (60, 1, "inaturalist", "Ana"),
        (60, 2, "inaturalist", "Bo"),
        (61, 0, "inaturalist", "Di"),
    ]


def test_identifiable_marks_the_reference_species() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), 1, pl.Series([60]))
    assert taxa.filter(pl.col("identifiable"))["gbif_key"].to_list() == [60]
    assert taxa["identifiable"].null_count() == 0


def test_datasets_credit_media_sources() -> None:
    taxa = bundle.select_taxa(_taxon(), _counts(), _qids(), min_photos=1)
    empty = _media("commons").clear()
    media = bundle.select_media(empty, _media("inat"), taxa)
    datasets = bundle.select_datasets(bundle.select_names(_names(), taxa), _datasets(), media)
    roles = dict(datasets.select("source", "role").rows())
    assert roles["inaturalist"] == "media"
    assert "wikimedia-commons" not in roles


def _write_inputs(data: Path) -> None:
    for step, frame, file in (
        ("gbif", _taxon(), "taxon.parquet"),
        ("gbif", _datasets(), "dataset.parquet"),
        ("occurrences", _counts(), "species_count.parquet"),
        ("wikidata", _qids(), "taxon_qid.parquet"),
        ("names", _names(), "taxon_name.parquet"),
        ("reference", pl.DataFrame({"gbif_key": [60]}), "species.parquet"),
        ("commons", _media("commons"), "media.parquet"),
        ("inat-photos", _media("inat"), "media.parquet"),
    ):
        (data / step).mkdir(parents=True, exist_ok=True)
        frame.write_parquet(data / step / file)
        (data / step / "manifest.json").write_text(
            json.dumps({"step": step, "source": {"name": step}}), encoding="utf-8"
        )


def _write_embeddings(
    data: Path, keys: tuple[int, ...] = (60,), revision: str = bioclip.REVISION
) -> np.ndarray:
    """Fake text embeddings of ``keys``, computed from the inputs currently in ``data``."""
    vectors = np.random.default_rng(0).normal(size=(len(keys), 4)).astype(np.float16)
    prompts = pl.DataFrame({"gbif_key": list(keys), "prompt": [f"a photo of {k}." for k in keys]})
    save_embeddings(
        data,
        "taxonomic_common",
        prompts,
        vectors,
        logit_scale=100.0,
        seconds=0.1,
        revision=revision,
    )
    return vectors


def test_run_writes_a_reproducible_bundle(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    _write_embeddings(tmp_path)
    out = bundle.run(tmp_path, version="2026-12-03")
    assert out == tmp_path / "bundle" / "2026-12-03"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "dexterite-reference"
    assert manifest["format_version"] == 2
    assert manifest["files"]["taxon.csv.gz"]["rows"] == 9
    assert manifest["files"]["taxon_media.csv.gz"]["rows"] == 5
    assert manifest["counts"]["identifiable_species"] == 1
    assert manifest["counts"]["species_by_media_count"] == {
        "identifiable/4": 1,
        "other/0": 1,
        "other/1": 1,
    }
    assert set(manifest["sources"]) >= {"commons", "inat-photos", "reference"}
    assert manifest["sources"]["gbif"] == {"name": "gbif"}

    with gzip.open(out / "taxon.csv.gz", "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(bundle.TAXON_COLUMNS)
    species = next(row for row in rows if row["gbif_key"] == "60")
    assert species["authorship"] == "(Linnaeus, 1758)"
    assert species["identifiable"] == "true"
    assert rows[0]["parent_key"] == ""
    assert rows[0]["identifiable"] == "false"

    with gzip.open(out / "taxon_media.csv.gz", "rt", encoding="utf-8", newline="") as f:
        media = list(csv.DictReader(f))
    assert list(media[0]) == list(bundle.MEDIA_COLUMNS)
    assert (media[0]["source"], media[0]["position"], media[0]["license"]) == (
        "wikimedia-commons",
        "0",
        "CC-BY-SA-3.0",
    )

    with gzip.open(out / "taxon_name.csv.gz", "rt", encoding="utf-8", newline="") as f:
        names = list(csv.DictReader(f))
    assert {row["name"] for row in names} == {
        "Pic épeiche",
        "Great Spotted Woodpecker",
        "Pied woodpecker",
    }
    assert {row["is_preferred"] for row in names} == {"true", "false"}

    def checksums(manifest: dict) -> dict[str, str]:
        files = {**manifest["files"], **manifest["embeddings"]["files"]}
        return {name: info["sha256"] for name, info in files.items()}

    again = json.loads((bundle.run(tmp_path, version="2026-12-03") / "manifest.json").read_text())
    assert checksums(again) == checksums(manifest)


def test_run_ships_the_embeddings_of_the_identifiable_species(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    vectors = _write_embeddings(tmp_path)
    out = bundle.run(tmp_path, version="2026-12-07")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    # The server loads the CSV files listed in "files" only; the embeddings stay apart.
    assert set(manifest["files"]) == {
        "taxon.csv.gz",
        "taxon_name.csv.gz",
        "taxon_media.csv.gz",
        "dataset.csv.gz",
    }
    embeddings = manifest["embeddings"]
    assert embeddings["model"] == {"name": bioclip.REPO, "revision": bioclip.REVISION}
    assert embeddings["prompt_style"] == "taxonomic_common"
    assert embeddings["dtype"] == "float16"
    assert embeddings["dimensions"] == 4
    assert embeddings["normalized"] is True
    assert embeddings["logit_scale"] == 100.0
    assert embeddings["species"] == 1
    for name in (bundle.EMBEDDINGS_FILE, bundle.EMBEDDING_KEYS_FILE):
        assert embeddings["files"][name]["sha256"] == sha256_file(out / name)
    np.testing.assert_array_equal(np.load(out / bundle.EMBEDDINGS_FILE), vectors)
    keys = np.load(out / bundle.EMBEDDING_KEYS_FILE)
    assert keys.dtype == np.int64
    assert keys.tolist() == [60]


def test_run_rejects_embeddings_computed_from_older_inputs(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    _write_embeddings(tmp_path)
    # A new English name changes the prompts: the embeddings must be computed again.
    names = pl.concat([_names(), _names().head(1).with_columns(pl.lit("Pic noir").alias("name"))])
    names.write_parquet(tmp_path / "names" / "taxon_name.parquet")
    with pytest.raises(bundle.EmbeddingsError, match="model embed"):
        bundle.run(tmp_path, version="2026-12-07")


def test_run_rejects_embeddings_of_other_species(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    _write_embeddings(tmp_path, keys=(60, 61))
    with pytest.raises(bundle.EmbeddingsError, match="identifiable"):
        bundle.run(tmp_path, version="2026-12-07")


def test_run_rejects_embeddings_of_another_model_revision(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    _write_embeddings(tmp_path, revision="0000000")
    with pytest.raises(bundle.EmbeddingsError, match="revision"):
        bundle.run(tmp_path, version="2026-12-07")


def test_run_rejects_missing_embeddings(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    with pytest.raises(bundle.EmbeddingsError, match="model embed"):
        bundle.run(tmp_path, version="2026-12-07")


def test_run_without_embeddings_is_for_the_server_only(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    out = bundle.run(tmp_path, version="2026-12-07", embeddings=False)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "embeddings" not in manifest
    assert not (out / bundle.EMBEDDINGS_FILE).exists()


@pytest.mark.parametrize("value", ["", "x"])
def test_blank_strings_become_null(value: str) -> None:
    frame = bundle._blank_to_null(pl.DataFrame({"a": [value], "b": [1]}))
    assert frame["a"].to_list() == [None if value == "" else value]
