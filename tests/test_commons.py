# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qs, quote

import httpx
import polars as pl

from dexterite_inference.importer import commons
from dexterite_inference.importer.wikidata import WdqsClient

# QID -> P18 file names.
P18 = {
    "Q25334": ["Dendrocopos major (male).jpg"],
    "Q25338": ["Picus viridis drawing.svg"],
    "Q25340": ["Dendrocopos minor NC.jpg"],
    "Q25341": ["Zz redirect.jpg"],
}

# Commons pages as the API returns them (formatversion=2), by title.
PAGES = {
    "File:Dendrocopos major (male).jpg": {
        "mime": "image/jpeg",
        "width": 3000,
        "height": 2000,
        "license": "cc-by-sa-4.0",
        "artist": '<a href="//commons.wikimedia.org/wiki/User:Martin">Martin &amp; Co</a>',
    },
    "File:Picus viridis drawing.svg": {
        "mime": "image/svg+xml",
        "width": 800,
        "height": 800,
        "license": "cc0",
        "artist": "Someone",
    },
    "File:Dendrocopos minor NC.jpg": {
        "mime": "image/jpeg",
        "width": 2000,
        "height": 2000,
        "license": "cc-by-nc-4.0",
        "artist": "Nc",
    },
    "File:Dryocopus martius.jpg": {
        "mime": "image/jpeg",
        "width": 1200,
        "height": 900,
        "license": "pd",
        "artist": None,
    },
}
REDIRECTS = {"File:Zz redirect.jpg": "File:Dryocopus martius.jpg"}


def _wdqs_handler(request: httpx.Request) -> httpx.Response:
    query = parse_qs(request.content.decode())["query"][0]
    qids = re.findall(r"wd:(Q\d+)", query)
    bindings = [
        {
            "i": {"type": "uri", "value": f"http://www.wikidata.org/entity/{q}"},
            "img": {
                "type": "uri",
                "value": "http://commons.wikimedia.org/wiki/Special:FilePath/"
                + quote(f.replace(" ", "_")),
            },
        }
        for q in qids
        for f in P18.get(q, [])
    ]
    return httpx.Response(200, json={"results": {"bindings": bindings}})


def _page(title: str) -> dict:
    spec = PAGES.get(title)
    if spec is None:
        return {"ns": 6, "title": title, "missing": True}
    meta = {"License": {"value": spec["license"]}}
    if spec["artist"]:
        meta["Artist"] = {"value": spec["artist"]}
    scale = commons.THUMB_WIDTH / spec["width"]
    return {
        "ns": 6,
        "title": title,
        "imageinfo": [
            {
                "url": f"https://upload.wikimedia.org/{quote(title)}",
                "thumburl": f"https://upload.wikimedia.org/thumb/{quote(title)}/500px",
                "thumbwidth": commons.THUMB_WIDTH,
                "thumbheight": round(spec["height"] * scale),
                "descriptionurl": f"https://commons.wikimedia.org/wiki/{quote(title)}",
                "width": spec["width"],
                "height": spec["height"],
                "mime": spec["mime"],
                "extmetadata": meta,
            }
        ],
    }


class CommonsApi:
    def __init__(self, maxlag_first: bool = False) -> None:
        self.calls = 0
        self.maxlag_first = maxlag_first

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.maxlag_first and self.calls == 1:
            return httpx.Response(200, json={"error": {"code": "maxlag", "info": "lagged"}})
        titles = request.url.params["titles"].split("|")
        normalized, redirects, pages = [], [], []
        for title in titles:
            target = title.replace("_", " ")
            if target != title:
                normalized.append({"from": title, "to": target})
            if target in REDIRECTS:
                redirects.append({"from": target, "to": REDIRECTS[target]})
                target = REDIRECTS[target]
            pages.append(_page(target))
        # Answer in two parts, as the API does when a result is too large.
        cont = request.url.params.get("iicontinue")
        half = len(pages) // 2
        if cont is None and len(pages) > 1:
            first = [dict(p) for p in pages]
            for p in first[half:]:
                p.pop("imageinfo", None)
            return httpx.Response(
                200,
                json={
                    "continue": {"iicontinue": "x", "continue": "||"},
                    "query": {"normalized": normalized, "redirects": redirects, "pages": first},
                },
            )
        return httpx.Response(200, json={"batchcomplete": True, "query": {"pages": pages}})


def _clients(api: CommonsApi) -> tuple[WdqsClient, commons.CommonsClient]:
    no_sleep = lambda _s: None  # noqa: E731
    wdqs = WdqsClient(
        http=httpx.Client(transport=httpx.MockTransport(_wdqs_handler)), sleep=no_sleep
    )
    client = commons.CommonsClient(
        http=httpx.Client(transport=httpx.MockTransport(api)), sleep=no_sleep
    )
    return wdqs, client


def test_plain_text_strips_html() -> None:
    assert commons.plain_text('<a href="x">Martin &amp; Co</a>\n <i>(talk)</i>') == (
        "Martin & Co (talk)"
    )
    assert commons.plain_text("<span></span>") is None
    assert len(commons.plain_text("a" * 1000) or "") == commons.MAX_AUTHOR


def test_clean_url_drops_tracking() -> None:
    url = "https://thumb.wikimedia.org/a/500px-A_%28b%29.jpg?utm_source=x&utm_campaign=y"
    assert commons.clean_url(url) == "https://thumb.wikimedia.org/a/500px-A_%28b%29.jpg"
    assert commons.clean_url("https://x/a.jpg?w=1&utm_content=t") == "https://x/a.jpg?w=1"


def test_parse_p18_decodes_file_names() -> None:
    body = json.dumps(
        {
            "results": {
                "bindings": [
                    {
                        "i": {"value": "http://www.wikidata.org/entity/Q1"},
                        "img": {
                            "value": "http://commons.wikimedia.org/wiki/Special:FilePath/"
                            "Pic%C3%A9peiche_%28m%C3%A2le%29.jpg"
                        },
                    }
                ]
            }
        }
    ).encode()
    assert commons.parse_p18(body) == [{"qid": "Q1", "file": "Picépeiche (mâle).jpg"}]


def test_truncated_p18_answer_splits_the_batch() -> None:
    answers = iter([b'{"results": {"bindings": [{"i": {"val', None, None])

    def handler(request: httpx.Request) -> httpx.Response:
        body = next(answers)
        return httpx.Response(200, content=body) if body else _wdqs_handler(request)

    client = WdqsClient(
        http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _s: None
    )
    qids = [f"Q{n}" for n in range(1000)] + ["Q25334"]
    rows = commons.query_p18(client, qids)
    assert rows == [{"qid": "Q25334", "file": "Dendrocopos major (male).jpg"}]


def test_imageinfo_follows_continue_normalization_and_redirects() -> None:
    api = CommonsApi(maxlag_first=True)
    _, client = _clients(api)
    rows = commons.fetch_imageinfo(
        client, ["Dendrocopos major (male).jpg", "Zz redirect.jpg", "Missing file.jpg"]
    )
    by_file = {row["file"]: row for row in rows}
    assert set(by_file) == {"Dendrocopos major (male).jpg", "Zz redirect.jpg"}
    major = by_file["Dendrocopos major (male).jpg"]
    assert major["author"] == "Martin & Co"
    assert major["license"] == "CC-BY-SA-4.0"
    assert major["width"] == 500 and major["height"] == 333
    assert major["url"].endswith("/500px")
    assert by_file["Zz redirect.jpg"]["license"] == "LicenseRef-Public-Domain"
    assert by_file["Zz redirect.jpg"]["author"] is None
    assert api.calls == 3  # maxlag retry, then two parts


def test_run_keeps_allowed_photos(tmp_path: Path) -> None:
    taxon = pl.DataFrame(
        {
            "gbif_key": [60, 61, 62, 63, 64, 65],
            "parent_key": [50] * 6,
            "rank": ["species"] * 6,
            "scientific_name": [
                "Dendrocopos major",
                "Dendrocopos minor",
                "Picus viridis",
                "Dryocopus martius",
                "Dendrocopos syriacus",
                "Unobserved one",
            ],
        }
    )
    counts = pl.DataFrame({"gbif_key": [60, 61, 62, 63, 64], "photo_observations": [9, 9, 9, 9, 9]})
    qids = pl.DataFrame(
        {
            "gbif_key": [60, 61, 62, 63, 64, 65],
            "qid": ["Q25334", "Q25340", "Q25338", "Q25341", "Q25334", "Q25334"],
            "candidates": [1] * 6,
        }
    )
    for step, frame, name in (
        ("gbif", taxon, "taxon.parquet"),
        ("occurrences", counts, "species_count.parquet"),
        ("wikidata", qids, "taxon_qid.parquet"),
    ):
        (tmp_path / step).mkdir(parents=True)
        frame.write_parquet(tmp_path / step / name)

    api = CommonsApi()
    wdqs, client = _clients(api)
    out = commons.run(tmp_path, snapshot="t", wdqs=wdqs, commons=client)
    media = pl.read_parquet(out / "media.parquet").sort("gbif_key")
    # 61: NC license, 62: drawing, 65: not observed. 64 shares the item of 60.
    assert media["gbif_key"].to_list() == [60, 63, 64]
    assert media["license"].to_list() == [
        "CC-BY-SA-4.0",
        "LicenseRef-Public-Domain",
        "CC-BY-SA-4.0",
    ]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["counts"]["species_with_photo"] == 3

    # A second run reuses the cache: no more API calls.
    calls = api.calls
    commons.run(tmp_path, snapshot="t", wdqs=wdqs, commons=client)
    assert api.calls == calls
