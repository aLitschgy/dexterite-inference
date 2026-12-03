# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import json
from pathlib import Path

import httpx
import polars as pl

from dexterite_inference.importer import occurrences
from dexterite_inference.importer.occurrences import GbifApiClient, fetch_counts

# Facet sorted by count, with a tie (key 3) that moves across the page boundary.
FACET = [(1, 50), (2, 40), (3, 30), (4, 30), (3, 30), (5, 2), (6, 1)]


def _client(calls: list[dict[str, str]], fail_first: bool = False) -> GbifApiClient:
    state = {"failed": not fail_first}

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if not state["failed"]:
            state["failed"] = True
            return httpx.Response(503)
        calls.append(params)
        offset, limit = int(params["facetOffset"]), int(params["facetLimit"])
        page = FACET[offset : offset + limit]
        body = {"facets": [{"counts": [{"name": str(k), "count": c} for k, c in page]}]}
        return httpx.Response(200, content=json.dumps(body))

    return GbifApiClient(
        http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None
    )


def test_pages_until_short_page_and_dedupes_ties(tmp_path: Path) -> None:
    calls: list[dict[str, str]] = []
    counts = fetch_counts(_client(calls, fail_first=True), {"kingdomKey": 1}, tmp_path, page_size=3)
    assert counts.rows() == [(1, 50), (2, 40), (3, 30), (4, 30), (5, 2), (6, 1)]
    assert [c["facetOffset"] for c in calls] == ["0", "3", "6"]
    assert calls[0]["facet"] == "speciesKey" and calls[0]["limit"] == "0"

    # Second run is served from the cache.
    again: list[dict[str, str]] = []
    assert fetch_counts(_client(again), {"kingdomKey": 1}, tmp_path, page_size=3).height == 6
    assert again == []


def test_stops_below_min_count(tmp_path: Path) -> None:
    calls: list[dict[str, str]] = []
    counts = fetch_counts(_client(calls), {}, tmp_path, min_count=30, page_size=2)
    assert counts["gbif_key"].to_list() == [1, 2, 3, 4]
    assert len(calls) == 3


def test_run_keeps_backbone_species(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "gbif").mkdir()
    pl.DataFrame(
        {"gbif_key": [1, 2, 3, 9], "rank": ["species", "species", "genus", "species"]}
    ).write_parquet(tmp_path / "gbif" / "taxon.parquet")
    monkeypatch.setattr(occurrences, "PAGE_SIZE", 100)
    out = occurrences.run(tmp_path, snapshot="test", client=_client([]))
    table = pl.read_parquet(out / "species_count.parquet")
    assert table.columns == ["gbif_key", "photo_observations"]
    assert table["gbif_key"].to_list() == [1, 2]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["counts"]["species_not_in_backbone"] == 4
