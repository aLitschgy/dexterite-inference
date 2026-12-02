# Third-party licenses: dependencies, models and datasets

Every new dependency, model and dataset adds a row here.
No NC (non-commercial) or "research only" clause is accepted.

## Datasets

| Name | Version | License | URL | Usage |
| --- | --- | --- | --- | --- |
| GBIF Backbone Taxonomy | 2023-08-28 | CC BY 4.0 | https://hosted-datasets.gbif.org/datasets/backbone/README.html | Reference taxonomy; vernacular names as a fallback, only from CC0 / CC BY / CC BY-SA source datasets. Citation: GBIF Secretariat (2023). GBIF Backbone Taxonomy. Checklist dataset https://doi.org/10.15468/39omei |
| Wikidata | WDQS snapshot recorded in `data/wikidata/manifest.json` | CC0 1.0 | https://www.wikidata.org/wiki/Wikidata:Licensing | Primary source of vernacular names (P1843) and labels, matched on GBIF taxon key (P846) |

## Python dependencies (runtime)

| Name | Version | License | URL |
| --- | --- | --- | --- |
| httpx | >= 0.28 | BSD-3-Clause | https://github.com/encode/httpx |
| Polars | >= 1.20 | MIT | https://github.com/pola-rs/polars |
| Typer | >= 0.15 | MIT | https://github.com/fastapi/typer |

## Python dependencies (development)

| Name | Version | License | URL |
| --- | --- | --- | --- |
| pytest | >= 8.3 | MIT | https://github.com/pytest-dev/pytest |
| Ruff | >= 0.9 | MIT | https://github.com/astral-sh/ruff |
| hatchling | >= 1.27 | MIT | https://github.com/pypa/hatch |
