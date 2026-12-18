# SPDX-License-Identifier: AGPL-3.0-only
"""Import-time model steps (PyTorch): download, ONNX export of the image encoder, text embeddings.

Nothing here is used by the inference service, which only loads the ONNX image encoder and the
precomputed, L2-normalized text embeddings.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from dexterite_inference.devices import onnx_providers, torch_device
from dexterite_inference.importer.download import download
from dexterite_inference.manifest import sha256_file, write_manifest
from dexterite_inference.model import bioclip

log = logging.getLogger(__name__)

PROMPT_STYLES = ("taxonomic_common", "taxonomic", "scientific")
DEFAULT_PROMPT_STYLE = "taxonomic_common"
RANKS = ("kingdom", "phylum", "class", "order", "family", "genus")
PARITY_MIN_COSINE = 0.9999


def model_dir(models: Path) -> Path:
    return models / bioclip.NAME


def fetch_weights(models: Path) -> Path:
    """Download the pinned weights once; verify the SHA-256 of an existing file."""
    path = model_dir(models) / bioclip.WEIGHTS.name
    if path.exists():
        if sha256_file(path) == bioclip.WEIGHTS.sha256:
            return path
        log.warning("%s has an unexpected SHA-256, downloading it again", path)
    log.info("Downloading %s (%.1f GB)", bioclip.WEIGHTS.url, bioclip.WEIGHTS.size / 1e9)
    download(bioclip.WEIGHTS.url, path, bioclip.WEIGHTS.sha256)
    return path


def load_model(weights: Path, device: str | None = None) -> Any:
    """Load BioCLIP 2 on ``device`` (default: the best available, see :mod:`devices`)."""
    import open_clip
    import torch

    torch.set_num_threads(os.cpu_count() or 1)
    model = open_clip.create_model(bioclip.ARCHITECTURE, pretrained=str(weights))
    return model.eval().to(device or torch_device())


def model_device(model: Any) -> Any:
    return next(model.parameters()).device


def torch_image_encoder(model: Any) -> Callable[[np.ndarray], np.ndarray]:
    """Encoder with the same contract as the ONNX one, running PyTorch on the model's device."""
    import torch

    encoder = image_encoder(model)
    device = model_device(model)

    def encode(pixels: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return encoder(torch.from_numpy(pixels).to(device)).float().cpu().numpy()

    return encode


def species_prompt(row: dict[str, Any], common_name: str | None, style: str) -> str:
    """Text prompt for one species, in the formats used to train BioCLIP.

    ``taxonomic`` joins the named ranks, kingdom to species ("Animalia Chordata Aves Passeriformes
    Turdidae Turdus merula"); missing ranks are skipped. ``taxonomic_common`` appends the English
    common name when there is one, as BioCLIP was trained on English names.
    """
    scientific = row["scientific_name"]
    if style == "scientific":
        return f"a photo of {scientific}."
    if style not in PROMPT_STYLES:
        raise ValueError(f"Unknown prompt style {style!r}, expected one of {PROMPT_STYLES}")
    genus = row.get("genus")
    ranks = [row[r] for r in RANKS if row.get(r) and r != "genus"]
    # The species epithet follows the genus, which is the first word of the scientific name.
    taxonomic = " ".join([*ranks, scientific if not genus else f"{genus} {_epithet(scientific)}"])
    prompt = f"a photo of {taxonomic}"
    if style == "taxonomic_common" and common_name:
        prompt += f" with common name {common_name}"
    return prompt + "."


def _epithet(scientific_name: str) -> str:
    return scientific_name.split(" ", 1)[1] if " " in scientific_name else scientific_name


def build_prompts(reference: pl.DataFrame, names: pl.DataFrame, style: str) -> pl.DataFrame:
    """Return ``gbif_key, prompt`` in reference order."""
    english = names.filter(pl.col("is_preferred") & (pl.col("lang") == "en")).select(
        "gbif_key", pl.col("name").alias("common_name")
    )
    rows = reference.join(english, on="gbif_key", how="left", maintain_order="left")
    prompts = [species_prompt(row, row["common_name"], style) for row in rows.iter_rows(named=True)]
    return rows.select("gbif_key").with_columns(pl.Series("prompt", prompts))


def image_encoder(model: Any) -> Any:
    """Image tower followed by L2 normalization, as exported to ONNX."""
    import torch

    class ImageEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, pixels: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.normalize(self.model.encode_image(pixels), dim=-1)

    return ImageEncoder().eval()


def export_onnx(model: Any, dest: Path) -> Path:
    import torch

    encoder = image_encoder(model)
    sample = torch.randn(2, 3, bioclip.IMAGE_SIZE, bioclip.IMAGE_SIZE)
    tmp = dest.with_name(dest.name + ".part")
    with torch.inference_mode():
        torch.onnx.export(
            encoder,
            (sample,),
            str(tmp),
            input_names=["pixels"],
            output_names=["embedding"],
            dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    tmp.replace(dest)
    return dest


def check_parity(model: Any, onnx_path: Path, images: np.ndarray) -> float:
    """Return the lowest cosine similarity between PyTorch and ONNX Runtime embeddings."""
    import onnxruntime as ort
    import torch

    with torch.inference_mode():
        expected = image_encoder(model)(torch.from_numpy(images).to(model_device(model)))
        expected = expected.float().cpu().numpy()
    session = ort.InferenceSession(str(onnx_path), providers=onnx_providers())
    actual = session.run(["embedding"], {"pixels": images})[0]
    return float(np.min(np.sum(expected * actual, axis=1)))


def encode_texts(model: Any, prompts: Sequence[str], batch_size: int = 256) -> np.ndarray:
    import open_clip
    import torch

    tokenizer = open_clip.get_tokenizer(bioclip.ARCHITECTURE)
    device = model_device(model)
    chunks = []
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            tokens = tokenizer(list(prompts[start : start + batch_size])).to(device)
            features = torch.nn.functional.normalize(model.encode_text(tokens), dim=-1)
            chunks.append(features.float().cpu().numpy().astype(np.float16))
            done = start + tokens.shape[0]
            if (start // batch_size) % 20 == 0 or done == len(prompts):
                rate = done / (time.monotonic() - started)
                log.info("Text embeddings: %d/%d (%.0f/s)", done, len(prompts), rate)
    return np.concatenate(chunks) if chunks else np.zeros((0, bioclip.EMBED_DIM), np.float16)


def run_export(models: Path, parity_images: np.ndarray) -> Path:
    """Download the weights, export the image encoder and check its parity with PyTorch."""
    weights = fetch_weights(models)
    # The ONNX graph is traced on the CPU, independent of any GPU.
    model = load_model(weights, device="cpu")
    out = model_dir(models)
    onnx_path = export_onnx(model, out / bioclip.IMAGE_ENCODER_ONNX)
    cosine = check_parity(model, onnx_path, parity_images)
    if cosine < PARITY_MIN_COSINE:
        raise RuntimeError(f"ONNX parity check failed: cosine {cosine:.6f} < {PARITY_MIN_COSINE}")
    write_manifest(
        out,
        "model",
        source={
            "name": bioclip.REPO,
            "revision": bioclip.REVISION,
            "license": bioclip.LICENSE,
            "weights": bioclip.WEIGHTS.name,
            "weights_sha256": bioclip.WEIGHTS.sha256,
        },
        files={bioclip.IMAGE_ENCODER_ONNX: {"sha256": sha256_file(onnx_path)}},
        counts={"parity_min_cosine": cosine, "parity_images": int(parity_images.shape[0])},
    )
    return out


EMBED_INPUTS = ("reference/species.parquet", "names/taxon_name.parquet")


def run_embed(data: Path, models: Path, style: str = DEFAULT_PROMPT_STYLE) -> Path:
    """Compute the text embeddings of the reference species for one prompt style."""
    reference = pl.read_parquet(data / "reference" / "species.parquet")
    names = pl.read_parquet(data / "names" / "taxon_name.parquet")
    prompts = build_prompts(reference, names, style)

    model = load_model(fetch_weights(models))
    started = time.monotonic()
    embeddings = encode_texts(model, prompts["prompt"].to_list())
    return save_embeddings(
        data,
        style,
        prompts,
        embeddings,
        # Scale applied to cosine similarities before the softmax, learned with the model.
        logit_scale=float(model.logit_scale.exp().item()),
        seconds=time.monotonic() - started,
    )


def save_embeddings(
    data: Path,
    style: str,
    prompts: pl.DataFrame,
    embeddings: np.ndarray,
    logit_scale: float,
    seconds: float,
    revision: str = bioclip.REVISION,
) -> Path:
    """Write ``<data>/embeddings/<style>/`` and its manifest.

    The manifest keeps the SHA-256 of the inputs the prompts were built from, so that the bundle
    export can refuse embeddings computed from an older reference set or older names.
    """
    out = data / "embeddings" / style
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "text_embeddings.npy", embeddings.astype(np.float16, copy=False))
    prompts.select("gbif_key", "prompt").with_row_index("row").write_parquet(
        out / "species.parquet"
    )
    write_manifest(
        out,
        "embeddings",
        inputs={name: {"sha256": sha256_file(data / name)} for name in EMBED_INPUTS},
        model={"name": bioclip.REPO, "revision": revision},
        params={
            "prompt_style": style,
            "dtype": "float16",
            "dimensions": int(embeddings.shape[1]),
            "normalized": True,
            "logit_scale": logit_scale,
        },
        files={"text_embeddings.npy": {"sha256": sha256_file(out / "text_embeddings.npy")}},
        counts={"species": prompts.height, "seconds": round(seconds, 1)},
    )
    return out


INT8_ONNX = "image_encoder.int8.onnx"


def run_quantize(models: Path) -> Path:
    """Dynamic int8 quantization of the ONNX image encoder (weights int8, activations fp32)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = model_dir(models)
    source, dest = out / bioclip.IMAGE_ENCODER_ONNX, out / INT8_ONNX
    tmp = dest.with_name(dest.name + ".part")
    quantize_dynamic(str(source), str(tmp), weight_type=QuantType.QInt8)
    tmp.replace(dest)
    return dest
