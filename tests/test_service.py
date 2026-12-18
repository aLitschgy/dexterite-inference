# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import io

import numpy as np
import polars as pl
from fastapi.testclient import TestClient
from PIL import Image

from dexterite_inference.service.app import create_app
from dexterite_inference.service.identifier import Identifier
from dexterite_inference.service.reference_set import ReferenceSet

# Toy "model": the image embedding is the normalized mean color of the image.
SPECIES = pl.DataFrame(
    {
        "gbif_key": [10, 20, 30, 40, 50, 60],
        "scientific_name": ["Rubra a", "Viridis b", "Caerulea c", "Flava d", "Alba e", "Nigra f"],
    }
)
EMBEDDINGS = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [0.2, 0.2, 0.2]], dtype=np.float16
)
EMBEDDINGS /= np.linalg.norm(EMBEDDINGS, axis=1, keepdims=True)
NAMES = pl.DataFrame(
    {"gbif_key": [10, 10], "lang": ["en", "fr"], "name": ["Red thing", "Chose rouge"]}
)


def mean_color(pixels: np.ndarray) -> np.ndarray:
    color = pixels.mean(axis=(2, 3)) + 2.0  # back to positive values
    return color / np.linalg.norm(color, axis=1, keepdims=True)


def identifier(temperature: float = 1.0) -> Identifier:
    return Identifier(
        mean_color, EMBEDDINGS, SPECIES, logit_scale=100.0, temperature=temperature, names=NAMES
    )


def jpeg(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(buffer, "JPEG")
    return buffer.getvalue()


def test_identify_returns_sorted_top5_with_names() -> None:
    with TestClient(create_app(identifier)) as client:
        response = client.post(
            "/v1/identify",
            files={"image": ("a.jpg", jpeg((255, 0, 0)), "image/jpeg")},
            params={"lang": "fr"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "imageomics/bioclip-2"
    candidates = body["candidates"]
    assert len(candidates) == 5
    assert candidates[0]["gbif_key"] == 10
    assert candidates[0]["name"] == "Chose rouge"
    assert all(c["name"] is None for c in candidates[1:])  # no fallback to another language
    scores = [c["score"] for c in candidates]
    assert scores == sorted(scores, reverse=True)


def test_scores_sum_to_one_and_temperature_flattens() -> None:
    pixels = np.random.default_rng(0).normal(size=(2, 3, 224, 224)).astype(np.float32)
    sharp, flat = identifier(1.0).scores(pixels), identifier(10.0).scores(pixels)
    np.testing.assert_allclose(sharp.sum(axis=1), 1.0, rtol=1e-5)
    assert flat.max() < sharp.max()


def test_rejects_non_images_and_reports_health() -> None:
    with TestClient(create_app(identifier)) as client:
        bad = client.post("/v1/identify", files={"image": ("a.jpg", b"not an image", "image/jpeg")})
        health = client.get("/healthz")
    assert bad.status_code == 415
    assert health.json()["species"] == 6


def test_identifier_from_a_reference_set_reports_the_bundle_version() -> None:
    reference = ReferenceSet(
        version="2026-12-07",
        embeddings=EMBEDDINGS,
        species=SPECIES,
        names=NAMES,
        logit_scale=100.0,
        prompt_style="taxonomic_common",
    )
    with TestClient(
        create_app(lambda: Identifier.from_reference(mean_color, reference, temperature=0.86))
    ) as client:
        health = client.get("/healthz").json()
        body = client.post(
            "/v1/identify",
            files={"image": ("a.jpg", jpeg((255, 0, 0)), "image/jpeg")},
            params={"lang": "en"},
        ).json()
    assert health["reference_version"] == body["reference_version"] == "2026-12-07"
    assert body["candidates"][0]["name"] == "Red thing"
