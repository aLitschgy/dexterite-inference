# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import polars as pl

from dexterite_inference.importer.names import merge_names


def _wikidata(rows: list[tuple[int, str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "gbif_key": k,
                "lang": lang,
                "name": name,
                "kind": kind,
                "source": "wikidata",
                "license": "CC0-1.0",
            }
            for k, lang, name, kind in rows
        ]
    )


def _gbif(rows: list[tuple[int, str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"gbif_key": k, "lang": lang, "name": name, "source": source, "license": "CC-BY-4.0"}
            for k, lang, name, source in rows
        ]
    )


def _preferred(merged: pl.DataFrame) -> dict[tuple[int, str], str]:
    return {
        (k, lang): name
        for k, lang, name in merged.filter(pl.col("is_preferred"))
        .select("gbif_key", "lang", "name")
        .rows()
    }


def test_label_match_wins_and_case_duplicates_merge() -> None:
    merged = merge_names(
        _wikidata(
            [
                (1, "en", "Eurasian Blackbird", "P1843"),
                (1, "en", "Common Blackbird", "P1843"),
                (1, "en", "common blackbird", "label"),
                (1, "fr", "Merle noir", "P1843"),
            ]
        ),
        _gbif([(1, "fr", "merle noir", "Catalogue of Life Checklist")]),
    )
    assert _preferred(merged) == {(1, "en"): "Common Blackbird", (1, "fr"): "Merle noir"}
    fr = merged.filter(pl.col("lang") == "fr")
    assert fr.height == 1
    assert fr.row(0, named=True)["source"] == "wikidata"
    assert fr.row(0, named=True)["support"] == 2


def test_gbif_is_fallback_and_support_breaks_ties() -> None:
    merged = merge_names(
        _wikidata([(2, "en", "Song Thrush", "P1843")]),
        _gbif(
            [
                (3, "en", "Fox", "UKSI"),
                (3, "en", "Red Fox", "Canidae"),
                (3, "en", "Red fox", "Catalogue of Life Checklist"),
            ]
        ),
    )
    assert _preferred(merged) == {(2, "en"): "Song Thrush", (3, "en"): "Red Fox"}


def test_exactly_one_preferred_per_taxon_and_language() -> None:
    merged = merge_names(
        _wikidata([(1, "en", "B", "P1843"), (1, "en", "A", "P1843"), (2, "fr", "C", "label")]),
        _gbif([(1, "en", "D", "X")]),
    )
    counts = merged.filter(pl.col("is_preferred")).group_by("gbif_key", "lang").len()
    assert counts["len"].to_list() == [1, 1]
    assert _preferred(merged)[(1, "en")] == "A"


def test_scientific_lookalikes_are_dropped() -> None:
    taxon = pl.DataFrame(
        {
            "gbif_key": [1, 2, 3, 4],
            "scientific_name": [
                "Lophopodella stuhlmanni",
                "Cylindroiulus caeruleocinctus",
                "Turdus merula",
                "Lynx rufus",
            ],
        }
    )
    synonym = pl.DataFrame({"accepted_key": [3], "name": ["Merula vulgaris"]})
    merged = merge_names(
        _wikidata(
            [
                (1, "fr", "Lophopodella stuhlmani", "label"),  # same genus, misspelled epithet
                (2, "fr", "Cylinroiulus caeruleocinctus", "label"),  # misspelled genus
                (3, "en", "Merula vulgaris", "label"),  # synonym
                (3, "fr", "Merle noir", "P1843"),  # Latin-looking pattern, but a real name
                (4, "fr", "Lynx roux", "P1843"),  # shares the genus, still a real name
                (4, "en", "Lynx (Lynx) rufus", "label"),  # subgenus form of the Latin name
                (3, "en", "Common Blackbird", "P1843"),
            ]
        ),
        _gbif([(3, "en", "Blackbird", "UKSI")]),
        taxon,
        synonym,
    )
    assert sorted(merged.select("gbif_key", "name").rows()) == [
        (3, "Blackbird"),
        (3, "Common Blackbird"),
        (3, "Merle noir"),
        (4, "Lynx roux"),
    ]
