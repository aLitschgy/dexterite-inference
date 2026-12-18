# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dexterite_inference.manifest import sha256_file
from dexterite_inference.model import bioclip
from dexterite_inference.service.reference_set import (
    ReferenceSetError,
    find_bundle,
    load_reference_set,
)

TAXON_HEADER = (
    "gbif_key,parent_key,rank,scientific_name,authorship,wikidata_qid,display_group,"
    "photo_observations,identifiable"
)
TAXON_CSV = f"""{TAXON_HEADER}
1,,kingdom,Animalia,,,,900,false
50,1,genus,Dendrocopos,,,birds,900,false
60,50,species,Dendrocopos major,"(Linnaeus, 1758)",Q25334,birds,500,true
61,50,species,Dendrocopos minor,,,birds,30,true
62,50,species,Dendrocopos leucotos,,,birds,3,false
"""
NAME_CSV = """gbif_key,lang,name,is_preferred,source,author,license
60,fr,Pic épeiche,true,wikidata,,CC0-1.0
60,en,Great Spotted Woodpecker,true,wikidata,,CC0-1.0
60,en,Pied woodpecker,false,The Clements Checklist,,CC-BY-4.0
61,de,Kleinspecht,true,wikidata,,CC0-1.0
62,fr,Pic à dos blanc,true,wikidata,,CC0-1.0
"""


def _gzip(path: Path, text: str) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write(text)


def write_bundle(
    directory: Path,
    keys: tuple[int, ...] = (61, 60),
    version: str = "2026-12-07",
    created_at: str = "2026-12-07T09:00:00+00:00",
    revision: str = bioclip.REVISION,
    embeddings: bool = True,
) -> np.ndarray:
    """Bundle as written by ``dexterite export bundle``, with 3-dimension embeddings."""
    directory.mkdir(parents=True)
    _gzip(directory / "taxon.csv.gz", TAXON_CSV)
    _gzip(directory / "taxon_name.csv.gz", NAME_CSV)
    vectors = np.eye(len(keys), 3, dtype=np.float16)
    manifest: dict = {
        "format": "dexterite-reference",
        "format_version": 2,
        "version": version,
        "created_at": created_at,
        "files": {},
    }
    if embeddings:
        np.save(directory / "text_embeddings.npy", vectors)
        np.save(directory / "text_embeddings_keys.npy", np.array(keys, dtype=np.int64))
        manifest["embeddings"] = {
            "model": {"name": bioclip.REPO, "revision": revision},
            "prompt_style": "taxonomic_common",
            "dtype": "float16",
            "dimensions": 3,
            "normalized": True,
            "logit_scale": 100.0,
            "species": len(keys),
            "files": {
                name: {"sha256": sha256_file(directory / name)}
                for name in ("text_embeddings.npy", "text_embeddings_keys.npy")
            },
        }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return vectors


def _edit_manifest(directory: Path, change) -> None:
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_loads_the_embeddings_in_their_row_order(tmp_path: Path) -> None:
    vectors = write_bundle(tmp_path / "b")
    reference = load_reference_set(tmp_path / "b", languages=["en", "fr"])
    assert reference.version == "2026-12-07"
    assert reference.logit_scale == 100.0
    assert reference.prompt_style == "taxonomic_common"
    assert reference.species.columns == ["gbif_key", "scientific_name"]
    assert reference.species.rows() == [(61, "Dendrocopos minor"), (60, "Dendrocopos major")]
    np.testing.assert_array_equal(reference.embeddings, vectors)


def test_keeps_preferred_names_in_the_service_languages(tmp_path: Path) -> None:
    write_bundle(tmp_path / "b")
    reference = load_reference_set(tmp_path / "b", languages=["en", "fr"])
    # Preferred names only, identifiable species only, no German.
    assert sorted(reference.names.select("gbif_key", "lang", "name").rows()) == [
        (60, "en", "Great Spotted Woodpecker"),
        (60, "fr", "Pic épeiche"),
    ]


def test_refuses_a_bundle_without_embeddings(tmp_path: Path) -> None:
    write_bundle(tmp_path / "b", embeddings=False)
    with pytest.raises(ReferenceSetError, match="no text embeddings"):
        load_reference_set(tmp_path / "b", languages=["en"])


def test_refuses_embeddings_with_another_checksum(tmp_path: Path) -> None:
    write_bundle(tmp_path / "b")
    np.save(tmp_path / "b" / "text_embeddings.npy", np.ones((2, 3), dtype=np.float16))
    with pytest.raises(ReferenceSetError, match="SHA-256"):
        load_reference_set(tmp_path / "b", languages=["en"])


def test_refuses_embeddings_of_another_model_revision(tmp_path: Path) -> None:
    write_bundle(tmp_path / "b", revision="0000000")
    with pytest.raises(ReferenceSetError, match="revision"):
        load_reference_set(tmp_path / "b", languages=["en"])


def test_refuses_embeddings_of_other_species(tmp_path: Path) -> None:
    # 62 is in the taxa but not identifiable; 61 is identifiable but missing.
    write_bundle(tmp_path / "b", keys=(60, 62))
    with pytest.raises(ReferenceSetError, match="identifiable"):
        load_reference_set(tmp_path / "b", languages=["en"])


def test_refuses_embeddings_of_the_wrong_shape(tmp_path: Path) -> None:
    write_bundle(tmp_path / "b")
    _edit_manifest(tmp_path / "b", lambda m: m["embeddings"].update(dimensions=768))
    with pytest.raises(ReferenceSetError, match="shape"):
        load_reference_set(tmp_path / "b", languages=["en"])


def test_refuses_another_format(tmp_path: Path) -> None:
    write_bundle(tmp_path / "b")
    _edit_manifest(tmp_path / "b", lambda m: m.update(format_version=1))
    with pytest.raises(ReferenceSetError, match="format"):
        load_reference_set(tmp_path / "b", languages=["en"])


def test_find_bundle_takes_the_latest_export(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    write_bundle(root / "2026-12-07", created_at="2026-12-07T09:00:00+00:00")
    # Custom version names do not sort by date: the export time decides.
    write_bundle(root / "custom", version="custom", created_at="2026-12-08T09:00:00+00:00")
    write_bundle(root / "2026-12-03", created_at="2026-12-03T09:00:00+00:00")
    (root / "incomplete").mkdir()
    assert find_bundle(tmp_path, environ={}) == root / "custom"


def test_find_bundle_prefers_the_environment(tmp_path: Path) -> None:
    write_bundle(tmp_path / "bundle" / "2026-12-07")
    chosen = tmp_path / "elsewhere"
    assert find_bundle(tmp_path, environ={"DEXTERITE_BUNDLE_DIR": str(chosen)}) == chosen


def test_find_bundle_without_any_bundle(tmp_path: Path) -> None:
    with pytest.raises(ReferenceSetError, match="export bundle"):
        find_bundle(tmp_path, environ={})


def test_names_frame_is_empty_but_typed_without_any_language_match(tmp_path: Path) -> None:
    write_bundle(tmp_path / "b")
    reference = load_reference_set(tmp_path / "b", languages=["ja"])
    assert reference.names.height == 0
    assert reference.names.schema["gbif_key"] == pl.Int64
