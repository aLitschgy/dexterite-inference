# SPDX-License-Identifier: AGPL-3.0-only
"""Command-line interface: ``dexterite import|model|eval|export ...``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from dexterite_inference.paths import data_dir, models_dir
from dexterite_inference.settings import languages

app = typer.Typer(no_args_is_help=True, help="Dextérité import pipeline and evaluation.")
import_app = typer.Typer(no_args_is_help=True, help="Reference-data import steps.")
app.add_typer(import_app, name="import")
model_app = typer.Typer(no_args_is_help=True, help="BioCLIP 2 export and text embeddings.")
app.add_typer(model_app, name="model")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation on iNaturalist open data.")
app.add_typer(eval_app, name="eval")
export_app = typer.Typer(no_args_is_help=True, help="Artefacts for dexterite-server.")
app.add_typer(export_app, name="export")


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _print_counts(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    typer.echo(json.dumps(manifest["counts"], indent=2, ensure_ascii=False))


@import_app.command("gbif")
def import_gbif(
    archive: Annotated[
        Path | None,
        typer.Option(help="Already downloaded backbone.zip (downloaded otherwise)."),
    ] = None,
    lang: Annotated[
        list[str] | None,
        typer.Option(help="Name language (repeatable). Default: $DEXTERITE_LANGUAGES, or en,fr."),
    ] = None,
    verify: Annotated[bool, typer.Option(help="Check the pinned archive SHA-256.")] = True,
) -> None:
    """GBIF Backbone animal taxonomy: taxa, synonyms, vernacular names."""
    from dexterite_inference.importer import gbif

    _print_counts(
        gbif.run(data_dir(), archive=archive, langs=lang or languages(), verify_checksum=verify)
    )


@import_app.command("wikidata")
def import_wikidata(
    lang: Annotated[
        list[str] | None,
        typer.Option(help="Name language (repeatable). Default: $DEXTERITE_LANGUAGES, or en,fr."),
    ] = None,
    batch_size: Annotated[int, typer.Option(help="GBIF keys per WDQS query.")] = 10_000,
    snapshot: Annotated[
        str | None,
        typer.Option(help="Cache name to resume an interrupted import (default: today)."),
    ] = None,
) -> None:
    """Wikidata items, vernacular names (P1843) and labels matched on GBIF keys (P846)."""
    from dexterite_inference.importer import wikidata

    _print_counts(
        wikidata.run(
            data_dir(), langs=lang or languages(), batch_size=batch_size, snapshot=snapshot
        )
    )


@import_app.command("names")
def import_names() -> None:
    """Merge Wikidata and GBIF names into taxon_name, with one preferred name per language."""
    from dexterite_inference.importer import names

    _print_counts(names.run(data_dir()))


@import_app.command("occurrences")
def import_occurrences(
    min_count: Annotated[int, typer.Option(help="Stop paging below this count.")] = 1,
    snapshot: Annotated[
        str | None,
        typer.Option(help="Cache name to resume an interrupted run (default: today)."),
    ] = None,
) -> None:
    """GBIF photographed human observations per animal species (facet counts only)."""
    from dexterite_inference.importer import occurrences

    _print_counts(occurrences.run(data_dir(), min_count=min_count, snapshot=snapshot))


@import_app.command("reference")
def import_reference(
    min_photos: Annotated[
        int,
        typer.Option(
            envvar="DEXTERITE_MIN_PHOTOS",
            help="Minimum photographed observations for a species to be identifiable.",
        ),
    ] = 20,
) -> None:
    """Reference set: species compared to images, chosen by GBIF photo observations."""
    from dexterite_inference.importer import reference

    _print_counts(reference.run(data_dir(), min_photos=min_photos))


@import_app.command("commons")
def import_commons(
    min_photos: Annotated[
        int, typer.Option(help="Species threshold, as for export bundle (0: all species).")
    ] = 1,
    snapshot: Annotated[
        str | None,
        typer.Option(help="Cache name to resume an interrupted import (default: today)."),
    ] = None,
) -> None:
    """One Wikimedia Commons photo per species (Wikidata P18), with author and license."""
    from dexterite_inference.importer import commons

    _print_counts(commons.run(data_dir(), min_photos=min_photos, snapshot=snapshot))


@import_app.command("inat-photos")
def import_inat_photos(
    snapshot: Annotated[str, typer.Option(help="iNaturalist open data snapshot (YYYYMMDD).")],
    min_photos: Annotated[
        int, typer.Option(help="Species threshold, as for export bundle (0: all species).")
    ] = 1,
    per_species: Annotated[int, typer.Option(help="Photos kept per species.")] = 5,
    min_side: Annotated[int, typer.Option(help="Minimum longest side of the original.")] = 500,
    seed: Annotated[int, typer.Option(help="Selection seed.")] = 0,
) -> None:
    """Reference photos from iNaturalist open data: CC0, CC BY, CC BY-SA, one per observer."""
    from dexterite_inference.importer import inat_photos

    _print_counts(
        inat_photos.run(
            data_dir(),
            snapshot,
            min_photos=min_photos,
            per_species=per_species,
            min_side=min_side,
            seed=seed,
        )
    )


@export_app.command("bundle")
def export_bundle(
    version: Annotated[
        str | None, typer.Option(help="Bundle version (default: today, YYYY-MM-DD).")
    ] = None,
    min_photos: Annotated[
        int,
        typer.Option(
            help="Minimum photographed observations for a species to be kept (0: all species)."
        ),
    ] = 1,
    media_per_species: Annotated[int, typer.Option(help="Reference photos per species.")] = 5,
    style: Annotated[
        str, typer.Option(help="Prompt style of the text embeddings shipped in the bundle.")
    ] = "taxonomic_common",
    embeddings: Annotated[
        bool,
        typer.Option(
            help="Ship the text embeddings (needs model embed first). Without them, the bundle "
            "is for the server database only: the inference service refuses it."
        ),
    ] = True,
) -> None:
    """Reference bundle: taxa, names, photos, credited datasets and text embeddings."""
    from dexterite_inference import bundle

    out = bundle.run(
        data_dir(),
        version=version,
        min_photos=min_photos,
        media_per_species=media_per_species,
        prompt_style=style,
        embeddings=embeddings,
    )
    typer.echo(str(out))
    _print_counts(out)


@model_app.command("export")
def model_export() -> None:
    """Download BioCLIP 2, export its image encoder to ONNX and check parity with PyTorch."""
    import numpy as np

    from dexterite_inference.model import export
    from dexterite_inference.model.preprocess import preprocess, synthetic_images

    images = np.stack([preprocess(image) for image in synthetic_images()])
    _print_counts(export.run_export(models_dir(), images))


@model_app.command("quantize")
def model_quantize() -> None:
    """Dynamic int8 variant of the ONNX image encoder, to compare with fp32."""
    from dexterite_inference.model import export

    typer.echo(str(export.run_quantize(models_dir())))


@model_app.command("bench")
def model_bench(runs: Annotated[int, typer.Option(help="Timed runs per encoder.")] = 20) -> None:
    """CPU seconds per image and peak memory of each ONNX image encoder."""
    from dexterite_inference.model import bench, bioclip

    for path in sorted((models_dir() / bioclip.NAME).glob("image_encoder*.onnx")):
        typer.echo(json.dumps(bench.bench(path, runs)))


@model_app.command("embed")
def model_embed(
    style: Annotated[
        str, typer.Option(help="Prompt style: taxonomic_common, taxonomic or scientific.")
    ] = "taxonomic_common",
) -> None:
    """Text embeddings of the reference species (needs import reference first)."""
    from dexterite_inference.model import export

    _print_counts(export.run_embed(data_dir(), models_dir(), style))


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:
    """Run the inference service (POST /v1/identify).

    It loads the latest bundle in the data directory, or the one in $DEXTERITE_BUNDLE_DIR.
    """
    import uvicorn

    uvicorn.run("dexterite_inference.service.app:app_from_env", factory=True, host=host, port=port)


@eval_app.command("build")
def eval_build(
    snapshot: Annotated[str, typer.Option(help="iNaturalist open data snapshot (YYYYMMDD).")],
    name: Annotated[str, typer.Option(help="Evaluation set name.")] = "inat-2025",
    since: Annotated[str, typer.Option(help="Earliest observation date.")] = "2025-01-01",
    per_stratum: Annotated[int, typer.Option(help="Photos per group x continent.")] = 150,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
    sampling: Annotated[
        str, typer.Option(help="stratified (groups x continents) or random (observations).")
    ] = "stratified",
    photos: Annotated[int, typer.Option(help="Photos kept with random sampling.")] = 4000,
) -> None:
    """Evaluation set: CC0 / CC BY iNaturalist photos, stratified by group and continent."""
    from dexterite_inference.evaluation import inat

    _print_counts(
        inat.run(
            data_dir(),
            snapshot,
            name,
            since,
            per_stratum,
            seed,
            sampling=sampling,
            random_photos=photos,
        )
    )


@eval_app.command("run")
def eval_run(
    name: Annotated[str, typer.Option(help="Evaluation set name.")] = "inat-2025",
    threshold: Annotated[
        list[int] | None, typer.Option(help="Reference thresholds to compare (repeatable).")
    ] = None,
    style: Annotated[str, typer.Option(help="Prompt style of the text embeddings.")] = (
        "taxonomic_common"
    ),
    encoder: Annotated[str, typer.Option(help="ONNX image encoder file.")] = "image_encoder.onnx",
    backend: Annotated[
        str, typer.Option(help="auto (GPU first, CPU last), torch or onnx.")
    ] = "auto",
) -> None:
    """Top-1 / top-5 accuracy, temperature and display bands, per group and continent."""
    from dexterite_inference.evaluation import run

    report = run.run(
        data_dir(), models_dir(), name, threshold or [20, 100], style, encoder, backend=backend
    )
    typer.echo(str(report))
