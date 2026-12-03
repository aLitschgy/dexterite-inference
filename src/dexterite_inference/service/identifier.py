# SPDX-License-Identifier: AGPL-3.0-only
"""Zero-shot identification: image embedding against precomputed species text embeddings.

Scores are a softmax over the whole reference set of ``logit_scale * cosine / temperature``.
``logit_scale`` is learned with the model; ``temperature`` is fitted by the evaluation
(temperature scaling) so that scores can be compared to the confidence thresholds.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

from dexterite_inference.devices import onnx_providers
from dexterite_inference.model import bioclip
from dexterite_inference.model.preprocess import preprocess

Encoder = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Candidate:
    gbif_key: int
    scientific_name: str
    score: float
    names: dict[str, str]


class Identifier:
    def __init__(
        self,
        encode: Encoder,
        embeddings: np.ndarray,
        species: pl.DataFrame,
        logit_scale: float,
        temperature: float = 1.0,
        names: pl.DataFrame | None = None,
        reference_version: str = "",
    ) -> None:
        if embeddings.shape[0] != species.height:
            raise ValueError("embeddings and species rows differ")
        self.encode = encode
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.keys = species["gbif_key"].to_numpy()
        self.scientific = species["scientific_name"].to_list()
        self.logit_scale = logit_scale
        self.temperature = temperature
        self.reference_version = reference_version
        self._names: dict[int, dict[str, str]] = {}
        if names is not None:
            for key, lang, name in names.select("gbif_key", "lang", "name").iter_rows():
                self._names.setdefault(key, {})[lang] = name

    @property
    def species_count(self) -> int:
        return int(self.keys.shape[0])

    def scores(self, pixels: np.ndarray) -> np.ndarray:
        """Softmax scores over the reference set, one row per preprocessed image."""
        image = self.encode(pixels.astype(np.float32, copy=False))
        logits = (self.logit_scale / self.temperature) * (image @ self.embeddings.T)
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def identify(self, image: Image.Image, top_k: int = 5) -> list[Candidate]:
        scores = self.scores(preprocess(image)[None])[0]
        top = np.argpartition(-scores, min(top_k, scores.size - 1))[:top_k]
        top = top[np.argsort(-scores[top])]
        return [
            Candidate(
                gbif_key=int(self.keys[i]),
                scientific_name=self.scientific[i],
                score=float(scores[i]),
                names=self._names.get(int(self.keys[i]), {}),
            )
            for i in top
        ]


def onnx_encoder(path: Path, threads: int | None = None) -> Encoder:
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    providers = onnx_providers(ort.get_available_providers())
    session = ort.InferenceSession(str(path), options, providers=providers)

    def encode(pixels: np.ndarray) -> np.ndarray:
        return session.run(["embedding"], {"pixels": pixels})[0]

    return encode


def load_identifier(
    data: Path,
    models: Path,
    prompt_style: str,
    temperature: float,
    languages: Sequence[str],
    threads: int | None = None,
) -> Identifier:
    """Load the ONNX image encoder, the text embeddings and the preferred names."""
    embeddings_dir = data / "embeddings" / prompt_style
    manifest = json.loads((embeddings_dir / "manifest.json").read_text(encoding="utf-8"))
    species = pl.read_parquet(embeddings_dir / "species.parquet").sort("row")
    reference = pl.read_parquet(
        data / "reference" / "species.parquet", columns=["gbif_key", "scientific_name"]
    )
    species = species.join(reference, on="gbif_key", how="left", maintain_order="left")
    names = (
        pl.read_parquet(data / "names" / "taxon_name.parquet")
        .filter(pl.col("is_preferred") & pl.col("lang").is_in(list(languages)))
        .join(species.select("gbif_key"), on="gbif_key", how="semi")
    )
    return Identifier(
        encode=onnx_encoder(models / bioclip.NAME / bioclip.IMAGE_ENCODER_ONNX, threads),
        embeddings=np.load(embeddings_dir / "text_embeddings.npy"),
        species=species,
        logit_scale=float(manifest["params"]["logit_scale"]),
        temperature=temperature,
        names=names,
        reference_version=manifest["files"]["text_embeddings.npy"]["sha256"][:12],
    )


def env_threads() -> int | None:
    value = os.environ.get("DEXTERITE_THREADS", "")
    return int(value) if value.isdigit() and int(value) > 0 else None
