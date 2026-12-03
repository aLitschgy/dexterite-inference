# Reference bundle (format version 1)

The reference bundle carries the taxa, names and credited datasets from the import pipeline to
the database of `dexterite-server`, which owns the schema and loads it
(`import-reference <bundle directory>`). Built by `uv run dexterite export bundle`, written to
`data/bundle/<version>/`.

A change that a loader of the current version cannot read (a removed or renamed column, a new
meaning) increments `format_version`; adding a column at the end does not.

## Files

| File | Content |
| --- | --- |
| `manifest.json` | Format, version, sources, parameters, SHA-256 and row count of each file |
| `taxon.csv.gz` | Taxa, every parent listed before its children |
| `taxon_name.csv.gz` | Common names of these taxa |
| `dataset.csv.gz` | Datasets to credit: taxonomy, counts and name sources |

CSV conventions: UTF-8, header row, comma separator, RFC 4180 quoting, `\n` line ends. An empty
unquoted field is null; no column holds empty strings. Booleans are `true` / `false`. Gzip files
have no timestamp, so the same inputs give the same checksums.

## `manifest.json`

| Field | Meaning |
| --- | --- |
| `format` | Always `dexterite-reference` |
| `format_version` | `1` |
| `version` | Bundle version (default: export date, `YYYY-MM-DD`) |
| `created_at`, `tool_version` | Export time and `dexterite-inference` version |
| `sources` | Provenance of the GBIF backbone, Wikidata snapshot and GBIF occurrence counts |
| `params.min_photos` | Species threshold (see below) |
| `files.<name>` | `sha256`, `rows`, `columns` of each CSV file |
| `counts` | Summary counts (taxa by rank, species by display group, names by language) |

## `taxon.csv.gz`

Animal species of the GBIF Backbone with at least `min_photos` photographed human observations
on GBIF (default 1, 0 keeps every species), hybrids excluded, and all their ancestors.

| Column | Type | Meaning |
| --- | --- | --- |
| `gbif_key` | integer | GBIF Backbone key, the pivot identifier |
| `parent_key` | integer, null for the kingdom | `gbif_key` of the parent, present in the file |
| `rank` | text | `kingdom`, `phylum`, `class`, `order`, `family`, `genus` or `species` |
| `scientific_name` | text | Canonical name, without authorship |
| `authorship` | text, nullable | Author and year |
| `wikidata_qid` | text, nullable | Wikidata item; two taxa may share one |
| `display_group` | text, nullable | `amphibians`, `arachnids`, `birds`, `fishes`, `insects`, `mammals`, `molluscs`, `other_invertebrates` or `reptiles`; null for the kingdom and phyla |
| `photo_observations` | integer | Photographed human observations on GBIF; for a higher taxon, the sum over its species in the bundle |

## `taxon_name.csv.gz`

| Column | Type | Meaning |
| --- | --- | --- |
| `gbif_key` | integer | Taxon, present in `taxon.csv.gz` |
| `lang` | text | ISO 639 language code |
| `name` | text | Common name |
| `is_preferred` | boolean | The name to display; at most one per taxon and language |
| `source` | text | `wikidata` or the title of the GBIF source dataset, a `source` of `dataset.csv.gz` |
| `author` | text, nullable | Author of the name when the source gives one (none so far) |
| `license` | text | `CC0-1.0`, `CC-BY-4.0` or `CC-BY-SA-4.0` |

Display rule, applied by the server: the name in the UI language, otherwise the scientific name,
never a name in another language.

## `dataset.csv.gz`

| Column | Type | Meaning |
| --- | --- | --- |
| `source` | text | Identifier, unique; matches `taxon_name.source` for name sources |
| `title` | text | Title to display in the credits |
| `role` | text | `taxonomy`, `counts` or `names` |
| `license` | text, nullable | SPDX identifier; null for the occurrence counts (no record is redistributed) |
| `doi` | text, nullable | DOI to cite |
| `url` | text, nullable | Dataset page or download URL |
