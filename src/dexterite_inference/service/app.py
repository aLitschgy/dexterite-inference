# SPDX-License-Identifier: AGPL-3.0-only
"""FastAPI application. Versioned internal contract: ``/v1/identify``.

The service never stores the uploaded image: it is decoded in memory and discarded.
"""

from __future__ import annotations

import io
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from dexterite_inference.model import bioclip
from dexterite_inference.service.identifier import Identifier

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = int(os.environ.get("DEXTERITE_MAX_UPLOAD_MB", "20")) * 1024 * 1024
TOP_K = 5
# Fitted on random iNaturalist observations, see docs/phase0-evaluation.md.
DEFAULT_TEMPERATURE = "0.86"
# Refuse decompression bombs well before Pillow's own limit.
Image.MAX_IMAGE_PIXELS = 60_000_000


class CandidateOut(BaseModel):
    gbif_key: int
    scientific_name: str
    name: str | None
    score: float


class ModelOut(BaseModel):
    model_name: str
    model_version: str
    reference_version: str
    species: int


class IdentifyOut(ModelOut):
    candidates: list[CandidateOut]


def create_app(load: Callable[[], Identifier]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.identifier = load()
        log.info("Identifier ready: %d species", app.state.identifier.species_count)
        yield

    app = FastAPI(title="Dextérité inference", version="1", lifespan=lifespan)

    def model_info(identifier: Identifier) -> dict:
        return {
            "model_name": bioclip.REPO,
            "model_version": bioclip.REVISION,
            "reference_version": identifier.reference_version,
            "species": identifier.species_count,
        }

    @app.get("/healthz")
    def healthz(request: Request) -> ModelOut:
        return ModelOut(**model_info(request.app.state.identifier))

    @app.post("/v1/identify")
    def identify(
        request: Request,
        image: Annotated[UploadFile, File(description="JPEG, PNG or WebP photo.")],
        lang: Annotated[
            str | None, Query(description="Language of the returned common names.")
        ] = None,
    ) -> IdentifyOut:
        content = image.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image too large")
        try:
            picture = Image.open(io.BytesIO(content))
            picture.load()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise HTTPException(415, "Unsupported or corrupted image") from exc
        identifier: Identifier = request.app.state.identifier
        candidates = identifier.identify(picture, TOP_K)
        return IdentifyOut(
            **model_info(identifier),
            candidates=[
                CandidateOut(
                    gbif_key=c.gbif_key,
                    scientific_name=c.scientific_name,
                    # No fallback to another language: clients show the scientific name.
                    name=c.names.get(lang) if lang else None,
                    score=c.score,
                )
                for c in candidates
            ],
        )

    return app


def app_from_env() -> FastAPI:
    """Application loading its files from the environment (used by ``dexterite serve``)."""
    from dexterite_inference.paths import data_dir, models_dir
    from dexterite_inference.service.identifier import env_threads, load_identifier
    from dexterite_inference.settings import languages

    return create_app(
        lambda: load_identifier(
            data_dir(),
            models_dir(),
            prompt_style=os.environ.get("DEXTERITE_PROMPT_STYLE", "taxonomic_common"),
            temperature=float(os.environ.get("DEXTERITE_TEMPERATURE", DEFAULT_TEMPERATURE)),
            languages=languages(),
            threads=env_threads(),
        )
    )
