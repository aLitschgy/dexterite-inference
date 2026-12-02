# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import polars as pl
import pytest

from dexterite_inference.importer import wikidata

# Fake Wikidata content: GBIF key -> list of (qid, kind, value, lang).
ITEMS: dict[str, list[tuple[str, str, str | None, str | None]]] = {
    "2490719": [
        ("Q25334", "qid", None, None),
        ("Q25334", "P1843", "Common Blackbird", "en"),
        ("Q25334", "P1843", "Eurasian Blackbird", "en-gb"),
        ("Q25334", "P1843", "Merle noir", "fr"),
        ("Q25334", "label", "common blackbird", "en"),
        ("Q25334", "label", "Merle noir", "fr"),
        # Duplicate item for the same key: the lowest QID wins.
        ("Q999999", "qid", None, None),
        ("Q999999", "P1843", "Wrong item name", "en"),
    ],
    "2490700": [
        ("Q25338", "qid", None, None),
        # English label equal to the scientific name: dropped.
        ("Q25338", "label", "Turdus philomelos", "en"),
        ("Q25338", "label", "Grive musicienne", "fr"),
    ],
}


def _binding(key: str, qid: str, kind: str, value: str | None, lang: str | None) -> dict:
    b = {
        "g": {"type": "literal", "value": key},
        "i": {"type": "uri", "value": f"http://www.wikidata.org/entity/{qid}"},
        "kind": {"type": "literal", "value": kind},
    }
    if value is not None:
        b["v"] = {"type": "literal", "value": value, "xml:lang": lang}
    return b


class FakeWdqs:
    """Answers like WDQS; can truncate the first responses or rate-limit."""

    def __init__(self, truncate_above: int | None = None, rate_limit_first: bool = False):
        self.truncate_above = truncate_above
        self.rate_limit_first = rate_limit_first
        self.calls: list[int] = []
        self.user_agents: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.user_agents.add(request.headers["User-Agent"])
        query = parse_qs(request.content.decode())["query"][0]
        keys = re.findall(r'"(\d+)"', query.split("}", 1)[0])
        self.calls.append(len(keys))
        if self.rate_limit_first:
            self.rate_limit_first = False
            return httpx.Response(429, headers={"Retry-After": "3"})
        bindings = [_binding(k, *row) for k in keys for row in ITEMS.get(k, [])]
        body = json.dumps(
            {"head": {"vars": ["g", "i", "kind", "v"]}, "results": {"bindings": bindings}}
        )
        if self.truncate_above is not None and len(keys) > self.truncate_above:
            body = body[: len(body) // 2]  # what a silently truncated WDQS stream looks like
        return httpx.Response(200, content=body.encode())


def make_client(fake: FakeWdqs, sleeps: list[float] | None = None) -> wikidata.WdqsClient:
    record = sleeps.append if sleeps is not None else (lambda _s: None)
    return wikidata.WdqsClient(http=httpx.Client(transport=httpx.MockTransport(fake)), sleep=record)


def test_build_query_contains_keys_and_language_filters() -> None:
    q = wikidata.build_query(["1", "2"], ["en", "fr"])
    assert 'VALUES ?g { "1" "2" }' in q
    assert 'langMatches(LANG(?v), "en") || langMatches(LANG(?v), "fr")' in q
    assert 'LANG(?v) IN ("en", "fr")' in q


def test_parse_bindings_rejects_truncated_json() -> None:
    with pytest.raises(wikidata.IncompleteResponseError):
        wikidata.parse_bindings(b'{"head": {}, "results": {"bindings": [ {"g": ')


def test_fetch_batch_splits_on_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wikidata, "MIN_BATCH_SIZE", 1)
    fake = FakeWdqs(truncate_above=2)
    keys = ["2490700", "2490719", "1", "2"]
    rows = wikidata.fetch_batch(make_client(fake), keys, ["en", "fr"])
    assert fake.calls == [4, 2, 2]
    assert {r["gbif_key"] for r in rows} == {"2490700", "2490719"}


def test_fetch_batch_gives_up_below_min_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wikidata, "MIN_BATCH_SIZE", 2)
    with pytest.raises(wikidata.IncompleteResponseError):
        wikidata.fetch_batch(make_client(FakeWdqs(truncate_above=0)), ["1", "2"], ["en"])


def test_client_honours_retry_after_and_sends_generic_user_agent() -> None:
    fake = FakeWdqs(rate_limit_first=True)
    sleeps: list[float] = []
    wikidata.WdqsClient(
        http=httpx.Client(transport=httpx.MockTransport(fake)), sleep=sleeps.append
    ).query(wikidata.build_query(["2490719"], ["en"]))
    assert sleeps[0] == 3.0
    assert len(fake.calls) == 2
    assert fake.user_agents == {wikidata.USER_AGENT}
    assert "@" not in wikidata.USER_AGENT


def test_timeout_error_triggers_split() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"java.util.concurrent.TimeoutException")

    client = wikidata.WdqsClient(
        http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _s: None
    )
    with pytest.raises(wikidata.IncompleteResponseError):
        client.query("SELECT * WHERE {}")


def _taxon() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "gbif_key": [2490719, 2490700, 1],
            "scientific_name": ["Turdus merula", "Turdus philomelos", "Animalia"],
        }
    )


def test_fetch_all_caches_batches(tmp_path: Path) -> None:
    fake = FakeWdqs()
    first = wikidata.fetch_all(make_client(fake), [2490719, 2490700, 1], tmp_path, batch_size=2)
    assert fake.calls == [2, 1]
    second = wikidata.fetch_all(make_client(fake), [2490719, 2490700, 1], tmp_path, batch_size=2)
    assert fake.calls == [2, 1]  # served from cache
    assert first.equals(second)


def test_build_tables(tmp_path: Path) -> None:
    raw = wikidata.fetch_all(make_client(FakeWdqs()), [2490719, 2490700, 1], tmp_path)
    taxon_qid, names = wikidata.build_tables(raw, _taxon())

    assert taxon_qid.rows() == [(2490700, "Q25338", 1), (2490719, "Q25334", 2)]
    assert names.select("gbif_key", "lang", "lang_tag", "name", "kind").rows() == [
        (2490700, "fr", "fr", "Grive musicienne", "label"),
        (2490719, "en", "en", "Common Blackbird", "P1843"),
        (2490719, "en", "en-gb", "Eurasian Blackbird", "P1843"),
        (2490719, "en", "en", "common blackbird", "label"),
        (2490719, "fr", "fr", "Merle noir", "P1843"),
        (2490719, "fr", "fr", "Merle noir", "label"),
    ]
    assert set(names["license"]) == {"CC0-1.0"}


def test_run_writes_outputs_and_manifest(tmp_path: Path) -> None:
    (tmp_path / "gbif").mkdir()
    _taxon().write_parquet(tmp_path / "gbif" / "taxon.parquet")
    out = wikidata.run(tmp_path, snapshot="test", client=make_client(FakeWdqs()))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["gbif_keys_with_item"] == 2
    assert manifest["counts"]["gbif_keys_with_several_items"] == 1
    assert manifest["source"]["snapshot"] == "test"
    assert (tmp_path / "raw" / "wikidata-test" / "en-fr").is_dir()
