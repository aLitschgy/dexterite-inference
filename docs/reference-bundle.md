# Reference bundle (format version 2)

The reference bundle carries the taxa, names and credited datasets from the import pipeline to
the database of `dexterite-server`, which owns the schema and loads it
(`import-reference <bundle directory>`), and the text embeddings of the identifiable species to
the inference service, which proposes only those species. Built by
`uv run dexterite export bundle`, written to `data/bundle/<version>/`.

A change that a loader of the current version cannot read (a removed or renamed column, a new
meaning) increments `format_version`; adding a column at the end does not.

## Files

| File | Content |
| --- | --- |
| `manifest.json` | Format, version, sources, parameters, SHA-256 and row count of each file |
| `taxon.csv.gz` | Taxa, every parent listed before its children |
| `taxon_name.csv.gz` | Common names of these taxa |
| `taxon_media.csv.gz` | Reference photos of the species: URL and attribution, never the image |
| `dataset.csv.gz` | Datasets to credit: taxonomy, counts, name and photo sources |
| `text_embeddings.npy` | BioCLIP 2 text embeddings of the identifiable species, for the inference service |
| `text_embeddings_keys.npy` | `gbif_key` of each row of `text_embeddings.npy` |

The server loads the files listed in `files` of the manifest and ignores the embeddings.

CSV conventions: UTF-8, header row, comma separator, RFC 4180 quoting, `\n` line ends. An empty
unquoted field is null; no column holds empty strings. Booleans are `true` / `false`. Gzip files
have no timestamp, so the same inputs give the same checksums.

## `manifest.json`

| Field | Meaning |
| --- | --- |
| `format` | Always `dexterite-reference` |
| `format_version` | `2` (1: no `taxon_media.csv.gz`, no `identifiable` column) |
| `version` | Bundle version (default: export date, `YYYY-MM-DD`) |
| `created_at`, `tool_version` | Export time and `dexterite-inference` version |
| `sources` | Provenance of the GBIF backbone, Wikidata snapshot, GBIF occurrence counts, identification reference set and photo sources (`commons`, `inat-photos`) |
| `params.min_photos` | Species threshold (see below) |
| `params.media_per_species` | Maximum photos per species (default 5) |
| `files.<name>` | `sha256`, `rows`, `columns` of each CSV file |
| `embeddings` | Text embeddings, see below; absent from a bundle exported with `--no-embeddings` (server database only) |
| `counts` | Summary counts (taxa by rank, species by display group, names by language, identifiable species, photos by source, species by number of photos) |

## Text embeddings

`text_embeddings.npy` is a NumPy array of `species` rows and `dimensions` columns (768 for
BioCLIP 2), L2-normalized, in `float16`; row `i` is the species whose `gbif_key` is element `i`
of `text_embeddings_keys.npy` (`int64`). The rows cover exactly the species marked
`identifiable` in `taxon.csv.gz`, each once. The service scores a photo by a softmax over every
row of `logit_scale * cosine / temperature` (see `docs/phase0-evaluation.md`).

| Field of `embeddings` | Meaning |
| --- | --- |
| `model.name`, `model.revision` | Model the embeddings were computed with: the service refuses another revision than its own |
| `prompt_style` | Text prompt of each species (`taxonomic_common`: ranks, scientific name and English common name) |
| `dtype`, `dimensions`, `normalized` | `float16`, `768`, `true` |
| `logit_scale` | Scale learned with the model, applied to cosine similarities before the softmax |
| `species` | Number of rows |
| `files.<name>` | `sha256` of the two files |

The export refuses embeddings computed from other inputs than the bundle (reference set and
names, checked by SHA-256); the service refuses a bundle whose files, model revision, shape or
species do not match.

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
| `identifiable` | boolean | `true` for the species the identification service can propose (its reference set, at least 20 photographed observations by default); `false` for the other species and every higher taxon |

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

## `taxon_media.csv.gz`

Up to `media_per_species` photos per species, ordered by `position`: the Wikimedia Commons
image of the species' Wikidata item (P18) first, when there is one, then iNaturalist open data
photos (research-grade observations, first photo of the observation, one photo per observer).

| Column | Type | Meaning |
| --- | --- | --- |
| `gbif_key` | integer | Species, present in `taxon.csv.gz` |
| `position` | integer | Display order, from 0 |
| `source` | text | `wikimedia-commons` or `inaturalist`, a `source` of `dataset.csv.gz` |
| `url` | text | Image of about 500 px on its longest side (Commons thumbnail, iNaturalist `medium`) |
| `source_url` | text | Page of the photo, to link the credit to |
| `author` | text, nullable | Author to credit; null only for CC0 and public domain photos without a named author |
| `license` | text | SPDX identifier: `CC0-1.0`, any `CC-BY-*` or `CC-BY-SA-*` version (ported versions keep their suffix, such as `CC-BY-SA-3.0-DE`), or `LicenseRef-Public-Domain` |
| `width`, `height` | integer | Size of the image at `url`, in pixels |

The images stay on their source servers; NC and ND licenses are never included. The server
credits each photo where it is shown, as `© author, license` with a link to `source_url`.

Coverage of bundle `2026-12-07` (Commons snapshot 2026-12-06, iNaturalist open data
2026-11-27): 474,236 photos (85,421 Commons, 388,815 iNaturalist), 14 MB compressed.

| Species | No photo | 1–2 photos | 3–5 photos |
| --- | --- | --- | --- |
| Identifiable (87,849) | 4,300 (5%) | 13,823 (16%) | 69,726 (79%) |
| Other (168,127) | 90,250 (54%) | 66,161 (39%) | 11,716 (7%) |

## `dataset.csv.gz`

| Column | Type | Meaning |
| --- | --- | --- |
| `source` | text | Identifier, unique; matches `taxon_name.source` for name sources |
| `title` | text | Title to display in the credits |
| `role` | text | `taxonomy`, `counts`, `names` or `media` |
| `license` | text, nullable | SPDX identifier; null for the occurrence counts (no record is redistributed) and the photo sources (licensed per photo, see `taxon_media.license`) |
| `doi` | text, nullable | DOI to cite |
| `url` | text, nullable | Dataset page or download URL |
