# SPDX-License-Identifier: AGPL-3.0-only
"""Import one illustration photo per species from Wikimedia Commons, through Wikidata P18.

1. The Wikidata items of the species (``wikidata/taxon_qid.parquet``) are asked for their
   image (P18) on the Wikidata Query Service, in batches of items.
2. The metadata of each file (author, license, a ~500 px thumbnail, description page) is read
   from the Commons API (``action=query&prop=imageinfo``), 50 files per request.

Files are kept only under an allowed license (see :mod:`dexterite_inference.importer.licenses`)
and, when the license requires attribution, with a named author. Drawings and other non-photo
formats (SVG, GIF...) are dropped. Responses are cached under ``<data>/raw/commons-<date>/`` so an
interrupted import resumes where it stopped.

Species: as in the bundle, species with at least ``min_photos`` photographed observations on
GBIF, hybrids excluded.

Output: ``<data>/commons/media.parquet`` and a manifest.
"""

from __future__ import annotations

import html
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import httpx
import polars as pl

from dexterite_inference.importer.licenses import ATTRIBUTION_PREFIX, commons_license
from dexterite_inference.importer.wikidata import (
    MIN_BATCH_SIZE,
    USER_AGENT,
    IncompleteResponseError,
    WdqsClient,
)
from dexterite_inference.manifest import write_manifest

log = logging.getLogger(__name__)

API = "https://commons.wikimedia.org/w/api.php"
SOURCE = "wikimedia-commons"
THUMB_WIDTH = 500
MIN_SIDE = 400
FILES_PER_REQUEST = 50
DEFAULT_P18_BATCH = 10_000
MAX_ATTEMPTS = 6
PHOTO_MIMES = ("image/jpeg", "image/png", "image/webp", "image/tiff")
MAX_AUTHOR = 300
FILE_PATH_PREFIX = "Special:FilePath/"

P18_QUERY = """\
SELECT ?i ?img WHERE {{
  VALUES ?i {{ {items} }}
  ?i wdt:P18 ?img .
}}"""

MEDIA_SCHEMA = {
    "file": pl.String,
    "url": pl.String,
    "source_url": pl.String,
    "author": pl.String,
    "license": pl.String,
    "width": pl.Int32,
    "height": pl.Int32,
    "mime": pl.String,
}


def build_p18_query(qids: Sequence[str]) -> str:
    return P18_QUERY.format(items=" ".join(f"wd:{q}" for q in qids))


def parse_p18(body: bytes) -> list[dict[str, str]]:
    """Rows ``qid, file`` from a WDQS JSON answer; the file name has spaces, no ``File:``.

    Raises :class:`IncompleteResponseError` when WDQS truncated the answer.
    """
    try:
        bindings = json.loads(body)["results"]["bindings"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise IncompleteResponseError(str(exc)) from exc
    rows = []
    for b in bindings:
        image = b["img"]["value"]
        if FILE_PATH_PREFIX not in image:
            continue
        rows.append(
            {
                "qid": b["i"]["value"].rsplit("/", 1)[-1],
                "file": unquote(image.split(FILE_PATH_PREFIX, 1)[1]).replace("_", " "),
            }
        )
    return rows


def query_p18(client: WdqsClient, qids: Sequence[str]) -> list[dict[str, str]]:
    """P18 of ``qids``, splitting the batch in halves while WDQS truncates its answer."""
    try:
        return parse_p18(client.query(build_p18_query(qids)))
    except IncompleteResponseError:
        if len(qids) <= MIN_BATCH_SIZE:
            raise
        half = len(qids) // 2
        log.warning("Incomplete WDQS response for %d items, splitting the batch", len(qids))
        return query_p18(client, qids[:half]) + query_p18(client, qids[half:])


def fetch_p18(
    client: WdqsClient, qids: Sequence[str], cache_dir: Path, batch_size: int = DEFAULT_P18_BATCH
) -> pl.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(set(qids), key=lambda q: int(q.removeprefix("Q")))
    batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    frames = []
    for index, batch in enumerate(batches):
        path = cache_dir / f"p18-{batch_size}-{index:05d}.parquet"
        if not path.exists():
            frame = pl.DataFrame(
                query_p18(client, batch),
                schema={"qid": pl.String, "file": pl.String},
            )
            _write_atomic(frame, path)
            log.info("P18 batch %d/%d: %d images", index + 1, len(batches), frame.height)
        frames.append(pl.read_parquet(path))
    return (
        pl.concat(frames) if frames else pl.DataFrame(schema={"qid": pl.String, "file": pl.String})
    )


def plain_text(value: str | None) -> str | None:
    """Text of an HTML metadata field (Commons ``Artist``), whitespace collapsed."""
    if not value:
        return None
    text = html.unescape(re.sub(r"<[^>]+>", " ", value))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_AUTHOR:
        text = text[: MAX_AUTHOR - 1].rstrip() + "…"
    return text or None


def clean_url(url: str | None) -> str | None:
    """Drop the ``utm_*`` tracking parameters Commons adds to thumbnail URLs."""
    if not url:
        return None
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query)))


class CommonsClient:
    """Polite Commons API client: sequential GET requests, ``maxlag``, retries."""

    def __init__(
        self,
        http: httpx.Client | None = None,
        endpoint: str = API,
        sleep: Callable[[float], None] = time.sleep,
        pause: float = 0.5,
    ) -> None:
        self.http = http or httpx.Client(timeout=httpx.Timeout(60.0, connect=30.0))
        self.endpoint = endpoint
        self.sleep = sleep
        self.pause = pause

    def get(self, params: dict[str, str]) -> dict[str, Any]:
        delay = 5.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self.http.get(
                    self.endpoint, params=params, headers={"User-Agent": USER_AGENT}
                )
            except httpx.TransportError as exc:
                log.warning("Commons transport error (attempt %d): %s", attempt, exc)
            else:
                if response.status_code == 200:
                    body = response.json()
                    if body.get("error", {}).get("code") != "maxlag":
                        if "error" in body:
                            raise RuntimeError(f"Commons API error: {body['error']}")
                        self.sleep(self.pause)
                        return body
                    log.warning("Commons maxlag (attempt %d)", attempt)
                elif response.status_code == 429 or response.status_code >= 500:
                    log.warning("Commons HTTP %d (attempt %d)", response.status_code, attempt)
                else:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, float(retry_after))
            self.sleep(delay)
            delay = min(delay * 2, 300.0)
        raise RuntimeError(f"Commons API still failing after {MAX_ATTEMPTS} attempts")


def imageinfo_params(files: Sequence[str]) -> dict[str, str]:
    return {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "maxlag": "5",
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": str(THUMB_WIDTH),
        "iiextmetadatafilter": "Artist|LicenseShortName|License",
        "titles": "|".join(f"File:{f}" for f in files),
    }


def fetch_imageinfo(client: CommonsClient, files: Sequence[str]) -> list[dict[str, Any]]:
    """Metadata rows (``MEDIA_SCHEMA``) for ``files``; missing files give no row."""
    params = imageinfo_params(files)
    pages: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    cont: dict[str, str] = {}
    while True:
        body = client.get({**params, **cont})
        query = body.get("query", {})
        for step in (*query.get("normalized", []), *query.get("redirects", [])):
            aliases[step["from"]] = step["to"]
        for page in query.get("pages", []):
            known = pages.setdefault(page["title"], page)
            if "imageinfo" in page:
                known["imageinfo"] = page["imageinfo"]
        if "continue" not in body:
            break
        cont = body["continue"]

    rows = []
    for name in files:
        title = f"File:{name}"
        for _ in range(3):  # normalization, then a redirect
            title = aliases.get(title, title)
        page = pages.get(title)
        if not page or page.get("missing") or not page.get("imageinfo"):
            continue
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        rows.append(
            {
                "file": name,
                "url": clean_url(info.get("thumburl") or info.get("url")),
                "source_url": info.get("descriptionurl"),
                "author": plain_text(meta.get("Artist", {}).get("value")),
                "license": commons_license(
                    meta.get("License", {}).get("value"),
                    meta.get("LicenseShortName", {}).get("value"),
                ),
                "width": info.get("thumbwidth") or info.get("width"),
                "height": info.get("thumbheight") or info.get("height"),
                "mime": info.get("mime"),
                "_original": max(info.get("width") or 0, info.get("height") or 0),
            }
        )
    return rows


def keep_photos(info: pl.DataFrame) -> pl.DataFrame:
    """Drop files with a refused license, no author when one is required, or not a photo."""
    return info.filter(
        pl.col("license").is_not_null()
        & pl.col("url").is_not_null()
        & pl.col("mime").is_in(PHOTO_MIMES)
        & (pl.col("_original") >= MIN_SIDE)
        & (pl.col("author").is_not_null() | ~pl.col("license").str.starts_with(ATTRIBUTION_PREFIX))
    ).drop("_original")


def fetch_files(client: CommonsClient, files: Sequence[str], cache_dir: Path) -> pl.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(set(files))
    batches = [
        ordered[i : i + FILES_PER_REQUEST] for i in range(0, len(ordered), FILES_PER_REQUEST)
    ]
    schema = {**MEDIA_SCHEMA, "_original": pl.Int32}
    frames = []
    for index, batch in enumerate(batches):
        path = cache_dir / f"files-{index:06d}.parquet"
        if not path.exists():
            _write_atomic(pl.DataFrame(fetch_imageinfo(client, batch), schema=schema), path)
            if index % 100 == 0:
                log.info("Commons files: batch %d/%d", index + 1, len(batches))
        frames.append(pl.read_parquet(path))
    return pl.concat(frames) if frames else pl.DataFrame(schema=schema)


def _write_atomic(frame: pl.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.replace(path)


def species_media(
    species: pl.DataFrame, qids: pl.DataFrame, p18: pl.DataFrame, files: pl.DataFrame
) -> pl.DataFrame:
    """One photo per species: the first P18 image (by file name) that passed the filters."""
    return (
        species.select("gbif_key")
        .join(qids.select("gbif_key", "qid"), on="gbif_key")
        .join(p18, on="qid")
        .join(keep_photos(files), on="file")
        .sort("gbif_key", "file")
        .unique("gbif_key", keep="first", maintain_order=True)
        .select("gbif_key", "qid", *MEDIA_SCHEMA)
    )


def run(
    data: Path,
    min_photos: int = 1,
    snapshot: str | None = None,
    wdqs: WdqsClient | None = None,
    commons: CommonsClient | None = None,
) -> Path:
    from dexterite_inference.bundle import select_species

    snapshot = snapshot or datetime.now(UTC).date().isoformat()
    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet")
    counts = pl.read_parquet(data / "occurrences" / "species_count.parquet")
    qids = pl.read_parquet(data / "wikidata" / "taxon_qid.parquet")
    species = select_species(taxon, counts, min_photos)
    species_qids = qids.join(species.select("gbif_key"), on="gbif_key", how="semi")

    cache = data / "raw" / f"commons-{snapshot}"
    p18 = fetch_p18(wdqs or WdqsClient(), species_qids["qid"].to_list(), cache)
    files = fetch_files(commons or CommonsClient(), p18["file"].to_list(), cache)
    media = species_media(species, qids, p18, files)

    out = data / "commons"
    out.mkdir(parents=True, exist_ok=True)
    media.write_parquet(out / "media.parquet")
    write_manifest(
        out,
        "commons",
        source={
            "name": "Wikimedia Commons",
            "api": API,
            "snapshot": snapshot,
            "wikidata_property": "P18",
        },
        params={"min_photos": min_photos, "thumb_width": THUMB_WIDTH, "min_side": MIN_SIDE},
        counts={
            "species": species.height,
            "species_with_item": species_qids.height,
            "images": p18.height,
            "files_found": files.height,
            "files_kept": keep_photos(files).height,
            "species_with_photo": media.height,
            "by_license": dict(media.group_by("license").len().sort("license").iter_rows()),
        },
    )
    return out
