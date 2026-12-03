# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dexterite_inference.model import bioclip
from dexterite_inference.model.export import build_prompts, species_prompt
from dexterite_inference.model.preprocess import preprocess, synthetic_images

BLACKBIRD = {
    "scientific_name": "Turdus merula",
    "kingdom": "Animalia",
    "phylum": "Chordata",
    "class": "Aves",
    "order": "Passeriformes",
    "family": "Turdidae",
    "genus": "Turdus",
}
# Ray-finned fish without a class in the GBIF Backbone.
PERCH = {
    **BLACKBIRD,
    "scientific_name": "Perca fluviatilis",
    "class": None,
    "order": "Perciformes",
    "family": "Percidae",
    "genus": "Perca",
}


def test_prompt_styles() -> None:
    assert species_prompt(BLACKBIRD, "Common Blackbird", "taxonomic_common") == (
        "a photo of Animalia Chordata Aves Passeriformes Turdidae Turdus merula"
        " with common name Common Blackbird."
    )
    assert species_prompt(BLACKBIRD, None, "taxonomic_common") == (
        "a photo of Animalia Chordata Aves Passeriformes Turdidae Turdus merula."
    )
    assert (
        species_prompt(BLACKBIRD, "Common Blackbird", "scientific") == "a photo of Turdus merula."
    )
    assert species_prompt(PERCH, None, "taxonomic") == (
        "a photo of Animalia Chordata Perciformes Percidae Perca fluviatilis."
    )
    with pytest.raises(ValueError):
        species_prompt(BLACKBIRD, None, "poem")


def test_build_prompts_uses_preferred_english_name_and_keeps_order() -> None:
    reference = pl.DataFrame([{"gbif_key": 2, **PERCH}, {"gbif_key": 1, **BLACKBIRD}])
    names = pl.DataFrame(
        {
            "gbif_key": [1, 1, 1],
            "lang": ["en", "en", "fr"],
            "name": ["Common Blackbird", "Eurasian Blackbird", "Merle noir"],
            "is_preferred": [True, False, True],
        }
    )
    prompts = build_prompts(reference, names, "taxonomic_common")
    assert prompts["gbif_key"].to_list() == [2, 1]
    assert prompts["prompt"][1].endswith("with common name Common Blackbird.")
    assert "common name" not in prompts["prompt"][0]


def test_preprocess_matches_open_clip() -> None:
    open_clip = pytest.importorskip("open_clip")
    transform = open_clip.image_transform(
        bioclip.IMAGE_SIZE,
        is_train=False,
        mean=bioclip.MEAN,
        std=bioclip.STD,
        interpolation="bicubic",
        resize_mode="shortest",
    )
    for image in synthetic_images():
        expected = transform(image).numpy()
        actual = preprocess(image)
        assert actual.shape == (3, 224, 224)
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, atol=1e-5)
