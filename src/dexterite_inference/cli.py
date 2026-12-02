# SPDX-License-Identifier: AGPL-3.0-only
"""Command-line interface: ``dexterite import ...``, later ``dexterite eval ...``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from dexterite_inference.paths import data_dir
from dexterite_inference.settings import languages

app = typer.Typer(no_args_is_help=True, help="Dextérité import pipeline and evaluation.")
import_app = typer.Typer(no_args_is_help=True, help="Reference-data import steps.")
app.add_typer(import_app, name="import")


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
