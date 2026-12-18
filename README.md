# dexterite-inference

Inference service (BioCLIP 2, ONNX Runtime, CPU) and reference-data import pipeline for
Dextérité, an open-source app to collect the animals you observe in the wild.

License: AGPL-3.0-only. Third-party licenses: [docs/LICENSES-THIRD-PARTY.md](docs/LICENSES-THIRD-PARTY.md).

## Setup

```sh
uv sync                              # PyTorch with CUDA (default, also runs on the CPU)
uv sync --no-group gpu --group cpu   # smaller CPU-only PyTorch
```

Import and evaluation steps use the fastest device available: CUDA, then Intel XPU, then Apple
MPS for PyTorch; CUDA, ROCm, DirectML, CoreML or OpenVINO for ONNX Runtime when its build offers
them. The CPU is the last resort. `DEXTERITE_DEVICE=cpu` (or `cuda:1`...) forces a device. The
inference service itself needs no GPU.

## Import pipeline

Each step reads and writes files under `data/` (not versioned, override with
`DEXTERITE_DATA_DIR`) and records a manifest (source, date, SHA-256, row counts). Steps can be
re-run one at a time.

Name languages come from `DEXTERITE_LANGUAGES` (comma-separated ISO 639 codes, default `en,fr`;
English is always included), or from repeated `--lang` options.

```sh
# 1. GBIF taxonomy (downloads the ~1 GB Backbone archive, or use --archive)
uv run dexterite import gbif

# 2. Wikidata items and names, matched on GBIF keys (~1 h for the whole animal kingdom;
#    resumable with --snapshot <date> after an interruption)
uv run dexterite import wikidata

# 3. Merge Wikidata (primary) and GBIF (fallback) names, one preferred name per language
uv run dexterite import names

# 4. Photographed human observations per species, from GBIF facet counts (~10 min)
uv run dexterite import occurrences

# 5. Reference photos: one Wikimedia Commons photo per species (Wikidata P18, Commons API),
#    then iNaturalist open data photos (needs the snapshot in data/raw/inaturalist-<snapshot>/)
uv run dexterite import commons
uv run dexterite import inat-photos --snapshot 20261127
```

Reference photos are kept only under CC0, public domain, or a CC BY or CC BY-SA license (any
version), with their author, license and source page. Outputs: `data/commons/media.parquet` and
`data/inat-photos/media.parquet`.

Outputs in `data/gbif/`:

| File | Content |
| --- | --- |
| `taxon.parquet` | Accepted animal taxa, kingdom to species, with parent and named hierarchy |
| `synonym.parquet` | Synonyms and infraspecific taxa of kept taxa (to match iNaturalist names) |
| `vernacular.parquet` | GBIF EN/FR vernacular names with source and license (CC0, CC BY, CC BY-SA only) |
| `vernacular_sources.parquet` | Kept and rejected names per source dataset, with its license |
| `dataset.parquet` | Backbone source datasets (title, license, DOI) |
| `manifest.json` | URL, version, archive SHA-256, row counts |

Outputs in `data/wikidata/`: `taxon_qid.parquet` (one item per GBIF key) and `names.parquet`
(P1843 vernacular names and labels, CC0). Output in `data/names/`: `taxon_name.parquet`
(`gbif_key, lang, name, is_preferred, kind, source, license, support`).

Display rule, applied by the consumers of `taxon_name`: the name in the UI language, otherwise
the scientific name (never a name borrowed from another language).

## Reference bundle

```sh
# Taxa, names, reference photos and credited datasets for the server database, and the text
# embeddings of the identifiable species for the inference service (needs import steps 1 to 5,
# import reference and model embed, step 7 below)
uv run dexterite export bundle                  # data/bundle/<today>/
uv run dexterite export bundle --min-photos 0   # every species, not only photographed ones
uv run dexterite export bundle --no-embeddings  # server database only, refused by the service
```

Format: [docs/reference-bundle.md](docs/reference-bundle.md). The server loads it with its
`import-reference` command. The export refuses text embeddings of another model revision, of
other species or computed from older inputs: run `model embed` again after `import reference`
or `import names`.

## Model, service and evaluation

```sh
# 6. Download BioCLIP 2 (pinned, SHA-256 checked) and export its image encoder to ONNX
uv run dexterite model export
uv run dexterite model quantize          # optional int8 variant
# 7. Text embeddings of the reference species (GPU: ~4 min, CPU: ~45 min)
uv run dexterite model embed

# 8. Reference bundle with the embeddings (see above)
uv run dexterite export bundle

# Inference service: POST /v1/identify (multipart field "image", optional ?lang=fr), on the
# latest bundle in data/bundle/ (or $DEXTERITE_BUNDLE_DIR)
uv run dexterite serve

# Evaluation on iNaturalist open data (AWS bucket), see docs/phase0-evaluation.md
uv run dexterite eval build --snapshot 20261127
uv run dexterite eval run
```

Service settings: `DEXTERITE_BUNDLE_DIR` (default: the most recently exported bundle in
`data/bundle/`), `DEXTERITE_TEMPERATURE` (default 0.86), `DEXTERITE_THREADS`, `DEXTERITE_MAX_UPLOAD_MB`
(default 20), `DEXTERITE_LANGUAGES`. Results of the phase 0 evaluation:
[docs/phase0-evaluation.md](docs/phase0-evaluation.md).

## Development

```sh
uv run pytest
uv run ruff check
uv run ruff format
```
