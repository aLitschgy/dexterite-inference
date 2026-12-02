# SPDX-License-Identifier: AGPL-3.0-only
"""Import Wikidata items, vernacular names (P1843) and labels for GBIF taxa (P846).

Wikidata content is CC0. Items are matched on the GBIF taxon key (P846), in batches of keys
sent to the Wikidata Query Service (WDQS).

WDQS silently truncates large results while still answering HTTP 200, so results are requested
as JSON: a truncated response is invalid JSON, and the batch is then split in two and retried.
Each batch response is cached under ``<data>/raw/wikidata-<date>/`` so an interrupted import
resumes where it stopped.

Outputs (in ``<data>/wikidata/``):

- ``taxon_qid.parquet``: one Wikidata item per GBIF key (lowest QID when several items share
  a key), with the number of candidate items.
- ``names.parquet``: vernacular names (``P1843``) and labels (``label``) per GBIF key and
  language. Labels identical to the scientific name are dropped.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from dexterite_inference import __version__
from dexterite_inference.manifest import write_manifest

log = logging.getLogger(__name__)

ENDPOINT = "https://query.wikidata.org/sparql"
# Generic User-Agent, as required by the Wikimedia policy, without personal contact details.
USER_AGENT = f"dexterite-inference/{__version__} (open-source taxonomy import; python-httpx)"
LICENSE = "CC0-1.0"
DEFAULT_LANGS = ("en", "fr")
DEFAULT_BATCH_SIZE = 10_000
MIN_BATCH_SIZE = 250
MAX_ATTEMPTS = 6

QUERY_TEMPLATE = """\
SELECT ?g ?i ?kind ?v WHERE {{
  VALUES ?g {{ {keys} }}
  ?i wdt:P846 ?g .
  {{ BIND("qid" AS ?kind) }}
  UNION
  {{ ?i wdt:P1843 ?v . FILTER({vernacular_filter}) BIND("P1843" AS ?kind) }}
  UNION
  {{ ?i rdfs:label ?v . FILTER({label_filter}) BIND("label" AS ?kind) }}
}}"""


class IncompleteResponseError(RuntimeError):
    """WDQS answered, but the body is not a complete result set (timeout or truncation)."""


def build_query(keys: Sequence[str], langs: Sequence[str]) -> str:
    # Vernacular names may carry regional tags (en-gb, fr-ca): match the language range.
    vernacular_filter = " || ".join(f'langMatches(LANG(?v), "{lang}")' for lang in langs)
    label_filter = "LANG(?v) IN ({})".format(", ".join(f'"{lang}"' for lang in langs))
    return QUERY_TEMPLATE.format(
        keys=" ".join(f'"{k}"' for k in keys),
        vernacular_filter=vernacular_filter,
        label_filter=label_filter,
    )


def parse_bindings(body: bytes) -> list[dict[str, str | None]]:
    """Turn a SPARQL JSON result into flat rows; raise if the body is incomplete."""
    try:
        bindings = json.loads(body)["results"]["bindings"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise IncompleteResponseError(str(exc)) from exc
    rows = []
    for b in bindings:
        value = b.get("v")
        rows.append(
            {
                "gbif_key": b["g"]["value"],
                "qid": b["i"]["value"].rsplit("/", 1)[-1],
                "kind": b["kind"]["value"],
                "value": value["value"] if value else None,
                "lang_tag": value.get("xml:lang") if value else None,
            }
        )
    return rows


class WdqsClient:
    """Minimal, polite WDQS client: sequential requests, retries, ``Retry-After`` support."""

    def __init__(
        self,
        http: httpx.Client | None = None,
        endpoint: str = ENDPOINT,
        sleep: Callable[[float], None] = time.sleep,
        pause: float = 1.0,
    ) -> None:
        self.http = http or httpx.Client(timeout=httpx.Timeout(120.0, connect=30.0))
        self.endpoint = endpoint
        self.sleep = sleep
        self.pause = pause

    def query(self, sparql: str) -> bytes:
        """Run one query and return the raw JSON body, retrying transient failures."""
        delay = 5.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self.http.post(
                    self.endpoint,
                    data={"query": sparql},
                    headers={
                        "Accept": "application/sparql-results+json",
                        "User-Agent": USER_AGENT,
                    },
                )
            except httpx.TransportError as exc:
                log.warning("WDQS transport error (attempt %d): %s", attempt, exc)
            else:
                if response.status_code == 200:
                    self.sleep(self.pause)
                    return response.content
                if response.status_code >= 500 and b"TimeoutException" in response.content:
                    # Query too heavy: retrying as is would time out again, split instead.
                    self.sleep(self.pause)
                    raise IncompleteResponseError("WDQS query timeout")
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After", "")
                    wait = float(retry_after) if retry_after.isdigit() else delay
                    log.warning(
                        "WDQS HTTP %d (attempt %d), waiting %.0fs",
                        response.status_code,
                        attempt,
                        wait,
                    )
                    self.sleep(wait)
                    delay = min(delay * 2, 300.0)
                    continue
                response.raise_for_status()
            self.sleep(delay)
            delay = min(delay * 2, 300.0)
        raise RuntimeError(f"WDQS still failing after {MAX_ATTEMPTS} attempts")


def fetch_batch(
    client: WdqsClient, keys: Sequence[str], langs: Sequence[str]
) -> list[dict[str, str | None]]:
    """Fetch one batch, splitting it in halves while responses come back incomplete."""
    try:
        return parse_bindings(client.query(build_query(keys, langs)))
    except IncompleteResponseError:
        if len(keys) <= MIN_BATCH_SIZE:
            raise
        half = len(keys) // 2
        log.warning("Incomplete WDQS response for %d keys, splitting the batch", len(keys))
        return fetch_batch(client, keys[:half], langs) + fetch_batch(client, keys[half:], langs)


def fetch_all(
    client: WdqsClient,
    keys: Iterable[int],
    cache_dir: Path,
    langs: Sequence[str] = DEFAULT_LANGS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> pl.DataFrame:
    """Fetch every key in deterministic batches, reusing cached batch files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sorted_keys = [str(k) for k in sorted(set(keys))]
    batches = [sorted_keys[i : i + batch_size] for i in range(0, len(sorted_keys), batch_size)]
    frames = []
    for index, batch in enumerate(batches):
        path = cache_dir / f"batch-{batch_size}-{index:05d}.parquet"
        if not path.exists():
            started = time.monotonic()
            rows = fetch_batch(client, batch, langs)
            frame = _rows_frame(rows)
            tmp = path.with_suffix(".tmp")
            frame.write_parquet(tmp)
            tmp.replace(path)
            log.info(
                "Batch %d/%d: %d keys, %d rows, %.1fs",
                index + 1,
                len(batches),
                len(batch),
                frame.height,
                time.monotonic() - started,
            )
        frames.append(pl.read_parquet(path))
    return pl.concat(frames) if frames else _rows_frame([])


def _rows_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "gbif_key": pl.String,
            "qid": pl.String,
            "kind": pl.String,
            "value": pl.String,
            "lang_tag": pl.String,
        },
    )


def qid_number(qid: pl.Expr) -> pl.Expr:
    return qid.str.strip_prefix("Q").cast(pl.Int64, strict=False)


def build_tables(raw: pl.DataFrame, taxon: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build ``taxon_qid`` and ``names`` from raw WDQS rows and the GBIF taxon table."""
    raw = raw.with_columns(pl.col("gbif_key").cast(pl.Int64, strict=False)).filter(
        pl.col("gbif_key").is_not_null()
    )

    taxon_qid = (
        raw.filter(pl.col("kind") == "qid")
        .unique(["gbif_key", "qid"])
        .sort("gbif_key", qid_number(pl.col("qid")))
        .group_by("gbif_key", maintain_order=True)
        .agg(pl.col("qid").first(), pl.len().cast(pl.Int32).alias("candidates"))
    )

    scientific = taxon.select("gbif_key", "scientific_name")
    names = (
        raw.filter(pl.col("kind") != "qid")
        # Only names attached to the item kept for that key.
        .join(taxon_qid.select("gbif_key", "qid"), on=["gbif_key", "qid"], how="semi")
        .join(scientific, on="gbif_key", how="left")
        .with_columns(
            pl.col("value").str.strip_chars().alias("name"),
            pl.col("lang_tag").str.split("-").list.first().str.to_lowercase().alias("lang"),
        )
        .filter(
            (pl.col("name") != "")
            & (
                pl.col("name").str.to_lowercase()
                != pl.col("scientific_name").fill_null("").str.to_lowercase()
            )
        )
        .select(
            "gbif_key",
            "qid",
            "lang",
            "lang_tag",
            "name",
            pl.col("kind"),
            pl.lit("wikidata").alias("source"),
            pl.lit(LICENSE).alias("license"),
        )
        .unique(["gbif_key", "lang", "name", "kind"], keep="first")
        .sort("gbif_key", "lang", "kind", "name", "lang_tag")
    )
    return taxon_qid.sort("gbif_key"), names


def run(
    data: Path,
    langs: Sequence[str] = DEFAULT_LANGS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    snapshot: str | None = None,
    client: WdqsClient | None = None,
) -> Path:
    """Run the whole step and return the output directory.

    ``snapshot`` names the cache directory (defaults to today's UTC date). Re-using the same
    snapshot resumes an interrupted import; a new one re-queries WDQS.
    """
    langs = tuple(langs)
    snapshot = snapshot or datetime.now(UTC).date().isoformat()
    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet")
    out = data / "wikidata"
    out.mkdir(parents=True, exist_ok=True)
    cache = data / "raw" / f"wikidata-{snapshot}" / "-".join(langs)

    raw = fetch_all(client or WdqsClient(), taxon["gbif_key"], cache, langs, batch_size)
    taxon_qid, names = build_tables(raw, taxon)
    taxon_qid.write_parquet(out / "taxon_qid.parquet")
    names.write_parquet(out / "names.parquet")

    write_manifest(
        out,
        "wikidata",
        source={
            "name": "Wikidata",
            "endpoint": ENDPOINT,
            "snapshot": snapshot,
            "license": LICENSE,
            "properties": {"gbif_key": "P846", "vernacular_name": "P1843"},
        },
        params={"langs": list(langs), "batch_size": batch_size},
        counts={
            "gbif_keys_queried": taxon.height,
            "gbif_keys_with_item": taxon_qid.height,
            "gbif_keys_with_several_items": taxon_qid.filter(pl.col("candidates") > 1).height,
            "names": names.height,
            "names_by_lang_kind": {
                f"{lang}/{kind}": n
                for lang, kind, n in names.group_by("lang", "kind")
                .len()
                .sort("lang", "kind")
                .rows()
            },
        },
    )
    return out
