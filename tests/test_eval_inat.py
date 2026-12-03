# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dexterite_inference.evaluation.inat import (
    animal_species,
    continents,
    match_taxa,
    read_tsv_chunks,
    sample,
    subsample_per_taxon,
)


def test_tsv_chunks_keep_whole_lines(tmp_path: Path) -> None:
    path = tmp_path / "t.csv.gz"
    lines = ["a\tb\tc"] + [f"{i}\tx{i}\t" for i in range(50)]
    path.write_bytes(gzip.compress(("\n".join(lines)).encode()))  # no trailing newline
    chunks = list(read_tsv_chunks(path, ["a", "b"], chunk_bytes=37))
    assert len(chunks) > 1
    table = pl.concat(chunks)
    assert table["a"].to_list() == [str(i) for i in range(50)]
    assert table["b"][49] == "x49"


def test_animal_species_and_matching() -> None:
    inat = pl.DataFrame(
        {
            "taxon_id": ["1", "2", "3", "4", "5", "6"],
            "ancestry": ["48460/1/2", "48460/1/2", "48460/47126", "48460/1", "48460/1", "48460/1"],
            "rank": ["species", "species", "species", "genus", "species", "species"],
            "name": [
                "Turdus merula",
                "Merula vulgaris",
                "Bellis perennis",
                "Turdus",
                "Ambigua nomen",
                "Ignota species",
            ],
            "active": ["true", "true", "true", "true", "true", "true"],
        }
    )
    animals = animal_species(inat)
    assert animals["taxon_id"].to_list() == [1, 2, 5, 6]
    taxon = pl.DataFrame(
        {
            "gbif_key": [100, 200, 300, 400],
            "rank": ["species"] * 4,
            "scientific_name": ["Turdus merula", "Other one", "Third one", "Turdus philomelos"],
        }
    )
    synonym = pl.DataFrame(
        {
            "accepted_key": [100, 200, 300],
            "name": ["Merula vulgaris", "Ambigua nomen", "Ambigua nomen"],
        }
    )
    mapping = match_taxa(animals, taxon, synonym).sort("taxon_id")
    assert mapping.rows() == [(1, 100, "exact"), (2, 100, "synonym")]


def test_sample_caps_strata_species_and_observers() -> None:
    n = 400
    rng = np.random.default_rng(1)
    candidates = pl.DataFrame(
        {
            "photo_id": np.arange(n),
            "gbif_key": rng.integers(0, 30, n),
            "observer_id": rng.integers(0, 60, n),
            "group": rng.choice(["birds", "insects"], n),
            "continent": rng.choice(["Europe", "Asia"], n),
        }
    )
    picked = sample(candidates, per_stratum=10, seed=0)
    per_stratum = picked.group_by("group", "continent").len()["len"]
    assert per_stratum.max() <= 10
    assert picked.unique(["group", "continent", "gbif_key"]).height == picked.height
    assert picked.unique(["group", "continent", "observer_id"]).height == picked.height
    splits = picked.group_by("split").len().sort("split")["len"].to_list()
    assert abs(splits[0] - splits[1]) <= 4
    assert sample(candidates, 10, 0).equals(picked)  # deterministic


def test_continents_nearest_country(tmp_path: Path) -> None:
    pytest.importorskip("shapely")

    def square(x: float, y: float, continent: str) -> dict:
        ring = [[x, y], [x + 10, y], [x + 10, y + 10], [x, y + 10], [x, y]]
        return {
            "type": "Feature",
            "properties": {"CONTINENT": continent},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }

    path = tmp_path / "c.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    square(0, 40, "Europe"),
                    square(100, 0, "Asia"),
                    square(60, -50, "Seven seas (open ocean)"),
                ],
            }
        )
    )
    lat = np.array([45.0, 5.0, 39.0, -45.0])
    lon = np.array([5.0, 105.0, -2.0, 65.0])
    assert continents(lat, lon, path) == ["Europe", "Asia", "Europe", "Other"]


def test_subsample_per_taxon() -> None:
    observations = pl.DataFrame({"taxon_id": [1] * 10 + [2] * 3, "x": range(13)})
    kept = subsample_per_taxon(observations, 4, seed=0)
    assert dict(kept.group_by("taxon_id").len().iter_rows()) == {1: 4, 2: 3}
    assert subsample_per_taxon(observations, 4, seed=0).equals(kept)


def test_random_sample_is_uniform_and_split() -> None:
    from dexterite_inference.evaluation.inat import random_sample

    candidates = pl.DataFrame(
        {"photo_id": range(100), "group": ["birds"] * 100, "continent": ["Europe"] * 100}
    )
    picked = random_sample(candidates, 40, seed=0)
    assert picked.height == 40 and picked["photo_id"].n_unique() == 40
    assert picked.group_by("split").len().sort("split")["len"].to_list() == [20, 20]
    assert random_sample(candidates, 40, seed=0).equals(picked)
