# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import polars as pl

from dexterite_inference.importer.reference import build_reference

ROWS = [
    # key, rank, phylum, class, order, photos
    (1, "species", "Chordata", "Aves", "Passeriformes", 500),
    (2, "species", "Chordata", "Squamata", None, 30),
    (3, "species", "Chordata", None, "Testudines", 25),
    (4, "species", "Chordata", None, "Perciformes", 40),
    (5, "species", "Arthropoda", "Insecta", "Diptera", 19),
    (6, "species", "Mollusca", "Gastropoda", None, 20),
    (7, "genus", "Chordata", "Aves", "Passeriformes", 900),
    (8, "species", "Cnidaria", "Anthozoa", None, 60),
    (9, "species", "Chordata", "Aves", "Anseriformes", 80),
]


def _inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    taxon = pl.DataFrame(
        [
            {
                "gbif_key": k,
                "rank": rank,
                "scientific_name": "Anas acuta x platyrhynchos" if k == 9 else f"Taxon {k}",
                "kingdom": "Animalia",
                "phylum": phylum,
                "class": cls,
                "order": order,
                "family": None,
                "genus": None,
            }
            for k, rank, phylum, cls, order, _ in ROWS
        ]
    )
    counts = pl.DataFrame(
        {"gbif_key": [r[0] for r in ROWS], "photo_observations": [r[5] for r in ROWS]}
    )
    return taxon, counts


def test_threshold_rank_and_groups() -> None:
    reference = build_reference(*_inputs(), min_photos=20)
    assert dict(reference.select("gbif_key", "group").rows()) == {
        1: "birds",
        8: "other_invertebrates",
        4: "fishes",
        2: "reptiles",
        3: "reptiles",
        6: "molluscs",
    }
    assert reference["photo_observations"].to_list() == [500, 60, 40, 30, 25, 20]


def test_threshold_is_a_setting() -> None:
    assert build_reference(*_inputs(), min_photos=100)["gbif_key"].to_list() == [1]
