# SPDX-License-Identifier: AGPL-3.0-only
"""Count GBIF occurrences per animal species, to choose the identification reference set.

Counts come from the facets of the public GBIF occurrence search API (no account needed). Only
counts are stored, never occurrence records. The default metric counts photographed human
observations (``basisOfRecord=HUMAN_OBSERVATION``, ``mediaType=StillImage``): it reflects what
people actually photograph, and leaves out fossils and museum specimens by construction.

Facets are sorted by count and paged with ``facetOffset``. Each page is cached under
``<data>/raw/gbif-occurrences-<date>/<metric>/`` so an interrupted run resumes. Paging stops at
the first page with fewer rows than requested, or once counts fall below ``min_count``.

Output: ``<data>/occurrences/species_count.parquet`` (``gbif_key, <metric>``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from dexterite_inference import __version__
from dexterite_inference.manifest import write_manifest

log = logging.getLogger(__name__)

ENDPOINT = "https://api.gbif.org/v1/occurrence/search"
USER_AGENT = f"dexterite-inference/{__version__} (open-source taxonomy import; python-httpx)"
ANIMALIA_KEY = 1
PAGE_SIZE = 10_000
MAX_ATTEMPTS = 6

METRICS: dict[str, dict[str, str]] = {
    "photo_observations": {
        "basisOfRecord": "HUMAN_OBSERVATION",
        "mediaType": "StillImage",
    },
}
DEFAULT_METRIC = "photo_observations"


class GbifApiClient:
    """Sequential GBIF API client with retries on 429, 5xx and transport errors."""

    def __init__(
        self,
        http: httpx.Client | None = None,
        endpoint: str = ENDPOINT,
        sleep: Callable[[float], None] = time.sleep,
        pause: float = 1.0,
    ) -> None:
        self.http = http or httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0))
        self.endpoint = endpoint
        self.sleep = sleep
        self.pause = pause

    def facet_page(
        self, filters: Mapping[str, str | int], field: str, offset: int, limit: int
    ) -> list[tuple[int, int]]:
        """Return ``(key, count)`` pairs of one facet page."""
        params = {
            **filters,
            "limit": 0,
            "facet": field,
            "facetLimit": limit,
            "facetOffset": offset,
        }
        delay = 5.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self.http.get(
                    self.endpoint, params=params, headers={"User-Agent": USER_AGENT}
                )
            except httpx.TransportError as exc:
                log.warning("GBIF transport error (attempt %d): %s", attempt, exc)
            else:
                if response.status_code == 200:
                    self.sleep(self.pause)
                    facets = response.json()["facets"]
                    counts = facets[0]["counts"] if facets else []
                    return [(int(c["name"]), int(c["count"])) for c in counts]
                if response.status_code != 429 and response.status_code < 500:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = float(retry_after)
                log.warning("GBIF HTTP %d (attempt %d)", response.status_code, attempt)
            self.sleep(delay)
            delay = min(delay * 2, 300.0)
        raise RuntimeError(f"GBIF API still failing after {MAX_ATTEMPTS} attempts")


def fetch_counts(
    client: GbifApiClient,
    filters: Mapping[str, str | int],
    cache_dir: Path,
    min_count: int = 1,
    page_size: int = PAGE_SIZE,
) -> pl.DataFrame:
    """Page through the ``speciesKey`` facet and return ``gbif_key, count``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    offset = 0
    while True:
        path = cache_dir / f"page-{page_size}-{offset:08d}.parquet"
        if not path.exists():
            rows = client.facet_page(filters, "speciesKey", offset, page_size)
            frame = pl.DataFrame(
                rows, schema={"gbif_key": pl.Int64, "count": pl.Int64}, orient="row"
            )
            tmp = path.with_suffix(".tmp")
            frame.write_parquet(tmp)
            tmp.replace(path)
            log.info(
                "Facet page at offset %d: %d species, lowest count %s",
                offset,
                frame.height,
                frame["count"].min(),
            )
        frame = pl.read_parquet(path)
        frames.append(frame)
        if frame.height < page_size or frame["count"].min() < min_count:
            break
        offset += page_size
    counts = pl.concat(frames)
    # Ties may move across page boundaries between requests: keep one row per key.
    return (
        counts.filter(pl.col("count") >= min_count)
        .group_by("gbif_key")
        .agg(pl.col("count").max())
        .sort("count", "gbif_key", descending=[True, False])
    )


def run(
    data: Path,
    metric: str = DEFAULT_METRIC,
    min_count: int = 1,
    snapshot: str | None = None,
    client: GbifApiClient | None = None,
) -> Path:
    """Run the step and return the output directory."""
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}, expected one of {sorted(METRICS)}")
    snapshot = snapshot or datetime.now(UTC).date().isoformat()
    filters = {"kingdomKey": ANIMALIA_KEY, "occurrenceStatus": "PRESENT", **METRICS[metric]}
    cache = data / "raw" / f"gbif-occurrences-{snapshot}" / metric
    counts = fetch_counts(client or GbifApiClient(), filters, cache, min_count).rename(
        {"count": metric}
    )

    taxon = pl.read_parquet(data / "gbif" / "taxon.parquet", columns=["gbif_key", "rank"])
    species = taxon.filter(pl.col("rank") == "species")
    known = counts.join(species, on="gbif_key", how="semi")

    out = data / "occurrences"
    out.mkdir(parents=True, exist_ok=True)
    known.write_parquet(out / "species_count.parquet")

    thresholds = (1, 5, 10, 20, 50, 100, 200, 500, 1000)
    write_manifest(
        out,
        "occurrences",
        source={
            "name": "GBIF.org occurrence search API (facet counts only)",
            "endpoint": ENDPOINT,
            "snapshot": snapshot,
            "filters": filters,
        },
        params={"metric": metric, "min_count": min_count},
        counts={
            "species_with_count": counts.height,
            "species_in_backbone": known.height,
            "species_not_in_backbone": counts.height - known.height,
            "species_at_or_above": {
                str(t): known.filter(pl.col(metric) >= t).height for t in thresholds
            },
        },
    )
    return out
