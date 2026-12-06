# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl

from dexterite_inference.importer import inat_photos


def _tsv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    lines = ["\t".join(header)] + ["\t".join(str(v) for v in row) for row in rows]
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode()))


def _uuid(n: int) -> str:
    return f"00000000-0000-0000-0000-{n:012d}"


def test_reduce_keeps_distinct_observers_and_cap() -> None:
    frame = pl.DataFrame(
        {
            "observation_uuid": [_uuid(i) for i in range(6)],
            "observer_id": [1, 1, 2, 3, 4, 5],
            "taxon_id": [7, 7, 7, 7, 7, 8],
            "_rank": [5, 1, 4, 3, 2, 9],
        },
        schema_overrides={"_rank": pl.UInt64},
    )
    kept = inat_photos.reduce_candidates(frame, per_taxon=3)
    assert sorted(kept.filter(pl.col("taxon_id") == 7)["_rank"].to_list()) == [1, 2, 3]
    assert kept.filter(pl.col("taxon_id") == 8).height == 1


def test_chunked_reduction_matches_a_single_pass(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "observations.csv.gz"
    rows = [
        [_uuid(i), i % 7, 0, 0, "", 100 + i % 3, "research" if i % 5 else "needs_id", "2020", ""]
        for i in range(300)
    ]
    header = [
        "observation_uuid",
        "observer_id",
        "latitude",
        "longitude",
        "positional_accuracy",
        "taxon_id",
        "quality_grade",
        "observed_on",
        "anomaly_score",
    ]
    _tsv(path, header, rows)
    taxa = pl.Series([100, 101])
    single = inat_photos.candidate_observations(path, taxa, per_taxon=4, seed=3)
    monkeypatch.setattr(inat_photos, "REDUCE_ROWS", 10)
    chunked = inat_photos.candidate_observations(path, taxa, per_taxon=4, seed=3, chunk_bytes=500)
    assert chunked.sort("observation_uuid").equals(single.sort("observation_uuid"))
    assert set(single["taxon_id"].to_list()) == {100, 101}
    assert single.group_by("taxon_id").len()["len"].to_list() == [4, 4]


def test_run_picks_licensed_first_photos(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "inaturalist-20261127"
    raw.mkdir(parents=True)
    _tsv(
        raw / "taxa.csv.gz",
        ["taxon_id", "ancestry", "rank_level", "rank", "name", "active"],
        [
            [11, "48460/1/2", 10, "species", "Dendrocopos major", "true"],
            [12, "48460/1/2", 10, "species", "Picus viridis", "true"],
        ],
    )
    # Observation n: observer, taxon, quality.
    observations = {
        1: (1, 11, "research"),
        2: (1, 11, "research"),  # same observer as 1
        3: (2, 11, "research"),
        4: (3, 11, "casual"),
        5: (4, 11, "research"),
        6: (5, 12, "research"),
        7: (6, 11, "research"),
    }
    _tsv(
        raw / "observations.csv.gz",
        [
            "observation_uuid",
            "observer_id",
            "latitude",
            "longitude",
            "positional_accuracy",
            "taxon_id",
            "quality_grade",
            "observed_on",
            "anomaly_score",
        ],
        [[_uuid(n), o, 1, 2, "", t, q, "2024-01-01", ""] for n, (o, t, q) in observations.items()],
    )
    # photo id, observation, license, width, height, position.
    photos = [
        (101, 1, "CC-BY", 2048, 1536, 0),
        (102, 2, "CC-BY-SA", 1024, 768, 0),
        (103, 3, "CC-BY-NC", 1024, 768, 0),  # refused license
        (104, 4, "CC0", 1024, 768, 0),  # casual observation
        (105, 5, "CC0", 300, 200, 0),  # too small
        (106, 6, "CC0", 800, 1200, 0),
        (107, 7, "CC-BY", 1024, 768, 1),  # not the first photo
    ]
    _tsv(
        raw / "photos.csv.gz",
        [
            "photo_uuid",
            "photo_id",
            "observation_uuid",
            "observer_id",
            "extension",
            "license",
            "width",
            "height",
            "position",
        ],
        [
            [f"p{p}", p, _uuid(n), observations[n][0], "jpg", lic, w, h, pos]
            for p, n, lic, w, h, pos in photos
        ],
    )
    _tsv(
        raw / "observers.csv.gz",
        ["observer_id", "login", "name"],
        [[1, "martin", "Martin Dupont"], [5, "jsmith", ""]],
    )
    gbif = tmp_path / "gbif"
    gbif.mkdir()
    pl.DataFrame(
        {
            "gbif_key": [60, 62],
            "parent_key": [50, 51],
            "rank": ["species", "species"],
            "scientific_name": ["Dendrocopos major", "Picus viridis"],
        }
    ).write_parquet(gbif / "taxon.parquet")
    pl.DataFrame({"accepted_key": [60], "name": ["Picus major"]}).write_parquet(
        gbif / "synonym.parquet"
    )
    (tmp_path / "occurrences").mkdir()
    pl.DataFrame({"gbif_key": [60, 62], "photo_observations": [5, 5]}).write_parquet(
        tmp_path / "occurrences" / "species_count.parquet"
    )

    out = inat_photos.run(tmp_path, "20261127", per_species=5)
    media = pl.read_parquet(out / "media.parquet")
    by_photo = {row["photo_id"]: row for row in media.iter_rows(named=True)}
    # 101 or 102 (one per observer), never 103, 104, 105, 107.
    assert set(by_photo) & {103, 104, 105, 107} == set()
    assert len(set(by_photo) & {101, 102}) == 1
    assert 106 in by_photo
    green = by_photo[106]
    assert green["gbif_key"] == 62
    assert green["author"] == "jsmith"  # no display name: the login
    assert green["license"] == "CC0-1.0"
    assert (green["width"], green["height"]) == (333, 500)
    assert green["url"] == "https://inaturalist-open-data.s3.amazonaws.com/photos/106/medium.jpg"
    assert green["source_url"] == "https://www.inaturalist.org/photos/106"
    first = by_photo.get(101) or by_photo[102]
    assert first["author"] == "Martin Dupont"
    assert first["license"] in ("CC-BY-4.0", "CC-BY-SA-4.0")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["counts"]["photos"] == 2
