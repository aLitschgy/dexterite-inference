# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import polars as pl
import pytest

from dexterite_inference.importer import gbif


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("http://creativecommons.org/publicdomain/zero/1.0/legalcode", "CC0-1.0"),
        ("http://creativecommons.org/licenses/by/4.0/legalcode", "CC-BY-4.0"),
        ("https://creativecommons.org/licenses/by-sa/3.0/", "CC-BY-SA-3.0"),
        ("http://creativecommons.org/licenses/by-nc/4.0/legalcode", "CC-BY-NC-4.0"),
        ("https://creativecommons.org/licenses/by-nc-sa/4.0/", "CC-BY-NC-SA-4.0"),
        ("This work is licensed under CC BY 4.0", "CC-BY-4.0"),
        ("Released under CC0", "CC0-1.0"),
        ("All rights reserved", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_license(text: str | None, expected: str | None) -> None:
    assert gbif.normalize_license(text) == expected


@pytest.mark.parametrize(
    ("code", "allowed"),
    [
        ("CC0-1.0", True),
        ("CC-BY-4.0", True),
        ("CC-BY-SA-4.0", True),
        ("CC-BY-NC-4.0", False),
        ("CC-BY-NC-SA-4.0", False),
        ("CC-BY-ND-4.0", False),
        (None, False),
    ],
)
def test_is_allowed_license(code: str | None, allowed: bool) -> None:
    assert gbif.is_allowed_license(code) is allowed


def test_resolve_parents_skips_unkept_and_same_rank_ancestors() -> None:
    kept = {1: "kingdom", 10: "genus", 100: "species", 101: "species", 102: "species"}
    parent_of = {1: None, 10: 1, 100: 10, 50: 10, 101: 50, 102: 100}
    assert gbif.resolve_parents(kept, parent_of) == {1: None, 10: 1, 100: 10, 101: 10, 102: 10}


def test_resolve_parents_survives_cycles() -> None:
    kept = {100: "species"}
    parent_of = {100: 200, 200: 300, 300: 200}
    assert gbif.resolve_parents(kept, parent_of) == {100: None}


def _extract(backbone_zip: Path, tmp_path: Path) -> dict[str, Path]:
    return gbif.extract_members(backbone_zip, ("Taxon.tsv", "VernacularName.tsv"), tmp_path / "raw")


def test_build_taxa(backbone_zip: Path, tmp_path: Path) -> None:
    files = _extract(backbone_zip, tmp_path)
    taxon, synonym = gbif.build_taxa(files["Taxon.tsv"])

    by_key = {row["gbif_key"]: row for row in taxon.iter_rows(named=True)}
    assert set(by_key) == {1, 44, 212, 729, 5290, 2490, 2490719, 2490700, 2490701}

    merula = by_key[2490719]
    assert merula["parent_key"] == 2490
    assert merula["scientific_name"] == "Turdus merula"
    assert merula["authorship"] == 'Linnaeus, 1758 "s.l."'
    assert (merula["class"], merula["family"], merula["genus"]) == ("Aves", "Turdidae", "Turdus")
    assert by_key[2490700]["parent_key"] == 2490  # through the unranked node
    assert by_key[2490701]["parent_key"] == 2490  # species parent skipped
    assert by_key[1]["parent_key"] is None
    assert by_key[2490]["parent_key"] == 5290

    rows = {row["gbif_key"]: row for row in synonym.iter_rows(named=True)}
    assert rows[7000000] == {
        "gbif_key": 7000000,
        "name": "Merula vulgaris",
        "rank": "species",
        "accepted_key": 2490719,
        "kind": "synonym",
    }
    assert rows[6100000]["accepted_key"] == 2490719
    assert rows[6100000]["kind"] == "infraspecific"
    assert 7000001 not in rows  # doubtful: neither taxon nor synonym


def test_build_vernacular_filters_language_and_license(backbone_zip: Path, tmp_path: Path) -> None:
    files = _extract(backbone_zip, tmp_path)
    taxon, _ = gbif.build_taxa(files["Taxon.tsv"])
    with zipfile.ZipFile(backbone_zip) as z:
        licenses = gbif.licenses_by_title(gbif.read_source_datasets(z))

    names, audit = gbif.build_vernacular(
        files["VernacularName.tsv"], taxon["gbif_key"].to_list(), licenses
    )

    assert names.rows() == [
        (2490719, "en", "Eurasian Blackbird", "Catalogue of Life Checklist", "CC-BY-4.0"),
        (2490719, "fr", "Merle noir", "Belgian Species List", "CC0-1.0"),
    ]
    rejected = {
        row["source"]: (row["license"], row["reason"])
        for row in audit.filter(pl.col("rejected") > 0).iter_rows(named=True)
    }
    assert rejected == {
        "The IUCN Red List of Threatened Species": ("CC-BY-NC-4.0", "license"),
        "Unknown checklist": (None, "license"),
        None: (None, "license"),
        "Turdidae": ("CC0-1.0", "unreliable_language"),
    }


def test_licenses_by_title_conflict_is_unknown() -> None:
    datasets = pl.DataFrame(
        {
            "key": ["a", "b", "c"],
            "title": ["Same", "Same", "Other"],
            "license_url": [None, None, None],
            "license": ["CC-BY-4.0", "CC-BY-NC-4.0", "CC0-1.0"],
            "doi": [None, None, None],
        }
    )
    result = dict(gbif.licenses_by_title(datasets).iter_rows())
    assert result == {"Same": None, "Other": "CC0-1.0"}


def test_run_end_to_end(backbone_zip: Path, tmp_path: Path) -> None:
    data = tmp_path / "data"
    out = gbif.run(data, archive=backbone_zip, verify_checksum=False)

    for name in ("taxon", "synonym", "vernacular", "vernacular_sources", "dataset"):
        assert (out / f"{name}.parquet").exists()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["step"] == "gbif"
    assert manifest["source"]["doi"] == gbif.BACKBONE_DOI
    assert manifest["counts"]["taxon"] == 9
    assert manifest["counts"]["taxon_by_rank"]["species"] == 3
    assert manifest["counts"]["taxon_without_parent"] == 0
    assert manifest["counts"]["vernacular"] == 2


def test_run_rejects_unexpected_archive(backbone_zip: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        gbif.run(tmp_path / "data", archive=backbone_zip)
