# dexterite-inference

Inference service (BioCLIP 2, ONNX Runtime, CPU) and reference-data import pipeline for
Dextérité, an open-source app to collect the animals you observe in the wild.

License: AGPL-3.0-only. Third-party licenses: [docs/LICENSES-THIRD-PARTY.md](docs/LICENSES-THIRD-PARTY.md).

## Setup

```sh
uv sync
```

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
```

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

## Development

```sh
uv run pytest
uv run ruff check
uv run ruff format
```
