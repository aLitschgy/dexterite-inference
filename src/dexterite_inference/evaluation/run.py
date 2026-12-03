# SPDX-License-Identifier: AGPL-3.0-only
"""Evaluate zero-shot identification on the iNaturalist evaluation set.

For each reference threshold (minimum photographed GBIF observations), the reference set is the
subset of species embeddings at or above it. Photos whose species is not in that reference set
are counted as misses: this is what a user would get.

The softmax temperature is fitted on the ``calibration`` half (negative log-likelihood, photos
whose species is in the reference set). Accuracy and display bands are reported on the ``test``
half, using the starting thresholds of the scoping document:

- high confidence: top score >= 0.80 and gap to the second >= 0.30 (one species preselected);
- medium confidence: top score >= 0.40 (top 3 shown);
- low confidence: below (higher rank or manual search).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from PIL import Image

from dexterite_inference.importer.occurrences import USER_AGENT
from dexterite_inference.model.preprocess import preprocess
from dexterite_inference.service.identifier import Encoder

log = logging.getLogger(__name__)

HIGH_SCORE, HIGH_GAP, MEDIUM_SCORE = 0.80, 0.30, 0.40
TEMPERATURE_RANGE = (0.05, 20.0)


def fetch_images(photos: pl.DataFrame, directory: Path, workers: int = 8) -> list[int]:
    """Download missing photos; return the ids that could not be fetched."""
    directory.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(timeout=60.0, headers={"User-Agent": USER_AGENT})

    def fetch(row: dict) -> int | None:
        path = directory / f"{row['photo_id']}.{row['extension']}"
        if path.exists():
            return None
        for attempt in range(3):
            try:
                response = client.get(row["url"])
                if response.status_code == 200:
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(response.content)
                    tmp.replace(path)
                    return None
                if response.status_code == 404:
                    return row["photo_id"]
            except httpx.TransportError:
                pass
            time.sleep(2**attempt)
        return row["photo_id"]

    with ThreadPoolExecutor(workers) as pool:
        failed = [r for r in pool.map(fetch, photos.iter_rows(named=True)) if r is not None]
    return failed


def make_encoder(models: Path, encoder: str, backend: str = "auto") -> tuple[Encoder, str]:
    """Image encoder for the evaluation, on the fastest device available.

    ``auto`` runs the PyTorch model on a GPU when there is one (its embeddings match the
    exported ONNX encoder, cosine >= 0.9999), otherwise the ONNX encoder with the best ONNX
    Runtime provider. Other encoder files (such as a quantized variant) always run in ONNX
    Runtime, since that is what is being measured.
    """
    from dexterite_inference.model import bioclip

    if backend not in ("auto", "torch", "onnx"):
        raise ValueError(f"Unknown backend {backend!r}")
    if backend != "onnx" and encoder == bioclip.IMAGE_ENCODER_ONNX:
        try:
            from dexterite_inference.devices import torch_device
            from dexterite_inference.model.export import (
                fetch_weights,
                load_model,
                torch_image_encoder,
            )

            device = torch_device()
        except ImportError:
            device = None
        if device is not None and (backend == "torch" or device != "cpu"):
            model = load_model(fetch_weights(models), device)
            return torch_image_encoder(model), f"torch-{device}"

    import onnxruntime as ort

    from dexterite_inference.devices import onnx_providers
    from dexterite_inference.service.identifier import onnx_encoder

    provider = onnx_providers(ort.get_available_providers())[0]
    return onnx_encoder(models / bioclip.NAME / encoder), f"onnx-{provider}"


def embed_images(paths: Sequence[Path], encode: Encoder, batch_size: int = 32) -> np.ndarray:
    """L2-normalized image embeddings."""
    chunks = []
    started = time.monotonic()
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                batch.append(preprocess(image))
        chunks.append(encode(np.stack(batch)))
        done = start + len(batch)
        if (start // batch_size) % 25 == 0 or done == len(paths):
            log.info(
                "Images: %d/%d (%.2fs/image)", done, len(paths), (time.monotonic() - started) / done
            )
    return np.concatenate(chunks)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(cosines: np.ndarray, labels: np.ndarray, scale: float, chunk: int = 256) -> float:
    """Mean negative log-likelihood of the true labels, computed in row chunks."""
    total = 0.0
    for start in range(0, labels.size, chunk):
        logits = scale * cosines[start : start + chunk]
        top = logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(logits - top).sum(axis=1)) + top[:, 0]
        rows = np.arange(logits.shape[0])
        total += float(np.sum(log_z - logits[rows, labels[start : start + chunk]]))
    return total / labels.size


def fit_temperature(cosines: np.ndarray, labels: np.ndarray, logit_scale: float) -> float:
    """Temperature minimizing the NLL of the true labels (golden-section search on log T).

    The NLL is convex in the inverse temperature, so the search converges to the optimum.
    Photos whose species is not in the reference set (label -1) are ignored.
    """
    known = labels >= 0
    cosines, labels = cosines[known], labels[known]
    lo, hi = np.log(TEMPERATURE_RANGE[0]), np.log(TEMPERATURE_RANGE[1])
    ratio = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        if nll(cosines, labels, logit_scale / np.exp(a)) < nll(
            cosines, labels, logit_scale / np.exp(b)
        ):
            hi = b
        else:
            lo = a
    return float(np.exp((lo + hi) / 2))


@dataclass
class Ranked:
    top5: np.ndarray  # (n, 5) indices into the reference set
    scores5: np.ndarray  # (n, 5) softmax scores


def rank(cosines: np.ndarray, logit_scale: float, temperature: float, chunk: int = 256) -> Ranked:
    """Top 5 candidates and their softmax scores, computed in row chunks."""
    tops, scores = [], []
    for start in range(0, cosines.shape[0], chunk):
        probabilities = softmax((logit_scale / temperature) * cosines[start : start + chunk])
        top = np.argpartition(-probabilities, 5, axis=1)[:, :5]
        top_scores = np.take_along_axis(probabilities, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        tops.append(np.take_along_axis(top, order, axis=1))
        scores.append(np.take_along_axis(top_scores, order, axis=1))
    if not tops:
        return Ranked(np.zeros((0, 5), int), np.zeros((0, 5)))
    return Ranked(np.concatenate(tops), np.concatenate(scores))


def weighted(
    hit1: np.ndarray, hit5: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    w = weights / weights.sum()
    return {
        "in_reference_weighted": round(float(w[labels >= 0].sum()), 4),
        "top1_weighted": round(float(w[hit1].sum()), 4),
        "top5_weighted": round(float(w[hit5].sum()), 4),
    }


def observation_weights(photos: pl.DataFrame, observations: Path) -> np.ndarray:
    """Weight of each photo: eligible observations of its taxon / sampled photos of it.

    The evaluation set holds about one photo per species and stratum, so it over-represents
    rare species; these weights rebalance it toward what people actually photograph.
    """
    frequency = (
        pl.scan_parquet(observations).group_by("taxon_id").agg(pl.len().alias("_obs")).collect()
    )
    weights = (
        photos.select("taxon_id")
        .join(frequency, on="taxon_id", how="left", maintain_order="left")
        .with_columns(pl.len().over("taxon_id").alias("_sampled"))
        .select((pl.col("_obs").fill_null(1) / pl.col("_sampled")).alias("w"))
    )
    return weights["w"].to_numpy().astype(np.float64)


def metrics(
    ranked: Ranked, labels: np.ndarray, weights: np.ndarray | None = None
) -> dict[str, float | int]:
    """Top-1/top-5 accuracy, calibration error and display bands for one set of photos.

    With ``weights`` (one per photo), weighted variants estimate the accuracy on a random
    observation rather than on a random species.
    """
    n = labels.size
    hit1 = ranked.top5[:, 0] == labels
    hit3 = (ranked.top5[:, :3] == labels[:, None]).any(axis=1)
    hit5 = (ranked.top5 == labels[:, None]).any(axis=1)
    top, second = ranked.scores5[:, 0], ranked.scores5[:, 1]
    high = (top >= HIGH_SCORE) & (top - second >= HIGH_GAP)
    medium = ~high & (top >= MEDIUM_SCORE)
    low = ~high & ~medium
    bins = np.minimum((top * 10).astype(int), 9)
    ece = sum(
        abs(hit1[bins == b].mean() - top[bins == b].mean()) * (bins == b).sum() / n
        for b in range(10)
        if (bins == b).any()
    )

    def share(mask: np.ndarray) -> float:
        return round(float(mask.mean()), 4) if n else 0.0

    def accuracy(hits: np.ndarray, mask: np.ndarray) -> float | None:
        return round(float(hits[mask].mean()), 4) if mask.any() else None

    return {
        "photos": int(n),
        **(weighted(hit1, hit5, labels, weights) if weights is not None and n else {}),
        "in_reference": share(labels >= 0),
        "top1": share(hit1),
        "top3": share(hit3),
        "top5": share(hit5),
        "ece": round(float(ece), 4),
        "high_share": share(high),
        "high_top1": accuracy(hit1, high),
        "medium_share": share(medium),
        "medium_top3": accuracy(hit3, medium),
        "low_share": share(low),
        "low_top5": accuracy(hit5, low),
    }


def run(
    data: Path,
    models: Path,
    name: str,
    thresholds: Sequence[int],
    prompt_style: str = "taxonomic_common",
    encoder: str = "image_encoder.onnx",
    reports: Path | None = None,
    backend: str = "auto",
) -> Path:

    out_dir = data / "eval" / name
    photos = pl.read_parquet(out_dir / "photos.parquet")
    images_dir = out_dir / "images"
    failed = fetch_images(photos, images_dir)
    if failed:
        log.warning("%d photos could not be downloaded and are skipped", len(failed))
    photos = photos.filter(~pl.col("photo_id").is_in(failed))

    variant = Path(encoder).stem
    cache = out_dir / f"image_embeddings-{variant}.npy"
    ids_cache = out_dir / f"image_embeddings-{variant}.ids.npy"
    ids = photos["photo_id"].to_numpy()
    if cache.exists() and np.array_equal(np.load(ids_cache), ids):
        images = np.load(cache)
        seconds_per_image, backend_used = None, "cache"
    else:
        paths = [images_dir / f"{p}.{e}" for p, e in photos.select("photo_id", "extension").rows()]
        started = time.monotonic()
        encode, backend_used = make_encoder(models, encoder, backend)
        log.info("Image encoder backend: %s", backend_used)
        images = embed_images(paths, encode)
        seconds_per_image = (time.monotonic() - started) / len(paths)
        np.save(cache, images)
        np.save(ids_cache, ids)

    embeddings_dir = data / "embeddings" / prompt_style
    manifest = json.loads((embeddings_dir / "manifest.json").read_text(encoding="utf-8"))
    logit_scale = float(manifest["params"]["logit_scale"])
    species = pl.read_parquet(embeddings_dir / "species.parquet").sort("row")
    counts = pl.read_parquet(
        data / "reference" / "species.parquet", columns=["gbif_key", "photo_observations"]
    )
    species = species.join(counts, on="gbif_key", how="left", maintain_order="left")
    text = np.load(embeddings_dir / "text_embeddings.npy").astype(np.float32)

    report: dict = {
        "eval_set": name,
        "encoder": encoder,
        "backend": backend_used,
        "prompt_style": prompt_style,
        "logit_scale": logit_scale,
        "seconds_per_image": seconds_per_image,
        "photos_skipped": len(failed),
        "thresholds": {},
    }
    is_test = (photos["split"] == "test").to_numpy()
    set_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sampling = set_manifest["params"].get("sampling", "stratified")
    if sampling == "random":
        # Photos already follow the observation frequency.
        test_weights = np.ones(int(is_test.sum()))
    else:
        since = set_manifest["params"]["since"]
        snapshot = set_manifest["source"]["snapshot"]
        observations = data / "eval" / "_cache" / f"observations-{snapshot}-{since}.parquet"
        test_weights = observation_weights(photos, observations)[is_test]
    report["sampling"] = sampling
    for threshold in thresholds:
        keep = (species["photo_observations"] >= threshold).to_numpy()
        keys = species["gbif_key"].to_numpy()[keep]
        index = {int(k): i for i, k in enumerate(keys)}
        labels = np.array([index.get(int(k), -1) for k in photos["gbif_key"]])
        cosines = images @ text[keep].T

        temperature = fit_temperature(cosines[~is_test], labels[~is_test], logit_scale)
        test = rank(cosines[is_test], logit_scale, temperature)
        raw = rank(cosines[is_test], logit_scale, 1.0)
        test_labels = labels[is_test]
        test_photos = photos.filter(pl.col("split") == "test")

        def by(column: str, test=test, test_labels=test_labels, test_photos=test_photos) -> dict:
            result = {}
            for value in sorted(test_photos[column].unique().to_list()):
                mask = (test_photos[column] == value).to_numpy()
                result[value] = metrics(
                    Ranked(test.top5[mask], test.scores5[mask]),
                    test_labels[mask],
                    test_weights[mask],
                )
            return result

        report["thresholds"][str(threshold)] = {
            "species": int(keep.sum()),
            "temperature": round(temperature, 4),
            "overall_uncalibrated": metrics(raw, test_labels, test_weights),
            "overall": metrics(test, test_labels, test_weights),
            "by_group": by("group"),
            "by_continent": by("continent"),
        }
        overall = report["thresholds"][str(threshold)]["overall"]
        log.info(
            "Threshold %d: %d species, T=%.3f, top1 %.3f, top5 %.3f",
            threshold,
            keep.sum(),
            temperature,
            overall["top1"],
            overall["top5"],
        )

    reports = reports or Path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"eval-{name}-{prompt_style}-{variant}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
