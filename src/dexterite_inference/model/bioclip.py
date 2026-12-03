# SPDX-License-Identifier: AGPL-3.0-only
"""Pinned BioCLIP 2 release. Runtime-safe: no PyTorch import here.

BioCLIP 2 (MIT license) is used as published, without retraining: an open_clip ViT-L/14 whose
weights are downloaded from Hugging Face at a pinned revision and verified by SHA-256.
"""

from __future__ import annotations

from dataclasses import dataclass

NAME = "bioclip-2"
REPO = "imageomics/bioclip-2"
REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"
LICENSE = "MIT"
ARCHITECTURE = "ViT-L-14"
EMBED_DIM = 768


@dataclass(frozen=True)
class RemoteFile:
    name: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{self.name}"


WEIGHTS = RemoteFile(
    "open_clip_model.safetensors",
    "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef",
    1_710_517_724,
)

# Image preprocessing from the published open_clip_config.json: resize the shortest side to 224
# (bicubic), center crop 224 x 224, normalize with the CLIP mean and standard deviation.
IMAGE_SIZE = 224
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)

IMAGE_ENCODER_ONNX = "image_encoder.onnx"
