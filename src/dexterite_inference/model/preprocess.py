# SPDX-License-Identifier: AGPL-3.0-only
"""BioCLIP 2 image preprocessing with Pillow and NumPy, matching open_clip's validation transform.

open_clip uses torchvision ``Resize(224, bicubic)`` on the shortest side, then
``CenterCrop(224)``, ``ToTensor`` and ``Normalize``. The same arithmetic is reproduced here so the
runtime image does not need PyTorch; a test checks parity with open_clip.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from dexterite_inference.model.bioclip import IMAGE_SIZE, MEAN, STD

_MEAN = np.asarray(MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.asarray(STD, dtype=np.float32).reshape(3, 1, 1)


def resize_shortest(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    width, height = image.size
    short, long = (width, height) if width <= height else (height, width)
    if short == size:
        return image
    new_long = int(size * long / short)  # torchvision truncates
    new_size = (size, new_long) if width <= height else (new_long, size)
    return image.resize(new_size, Image.Resampling.BICUBIC)


def center_crop(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    width, height = image.size
    left = round((width - size) / 2.0)
    top = round((height - size) / 2.0)
    return image.crop((left, top, left + size, top + size))


def preprocess(image: Image.Image, exif_transpose: bool = True) -> np.ndarray:
    """Return a ``(3, 224, 224)`` float32 array ready for the image encoder."""
    if exif_transpose:
        image = ImageOps.exif_transpose(image)
    image = center_crop(resize_shortest(image.convert("RGB")))
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (array - _MEAN) / _STD


def synthetic_images(count: int = 4, seed: int = 0) -> list[Image.Image]:
    """Deterministic test images of various sizes (gradients plus noise), for parity checks."""
    rng = np.random.default_rng(seed)
    sizes = [(640, 480), (300, 500), (224, 224), (1024, 683)]
    images = []
    for i in range(count):
        width, height = sizes[i % len(sizes)]
        x = np.linspace(0, 255, width)[None, :, None]
        y = np.linspace(0, 255, height)[:, None, None]
        base = np.concatenate([x + 0 * y, y + 0 * x, (x + y) / 2], axis=2)
        noisy = base + rng.normal(0, 25, size=(height, width, 3))
        images.append(Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)))
    return images
