# Third-party licenses: dependencies, models and datasets

Every new dependency, model and dataset adds a row here.
No NC (non-commercial) or "research only" clause is accepted.

## Models

| Name | Version | License | URL | Usage |
| --- | --- | --- | --- | --- |
| BioCLIP 2 | Hugging Face revision `2957b322090f9cb17ae72c71981c7218a28d81e0`, `open_clip_model.safetensors` SHA-256 `b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef` | MIT | https://huggingface.co/imageomics/bioclip-2 | Zero-shot species identification, used as published (no retraining). Fine-tuned by its authors from LAION CLIP ViT-L/14 (MIT). Citation: Gu et al. (2025), BioCLIP 2, https://doi.org/10.57967/hf/5765 |

## Datasets

| Name | Version | License | URL | Usage |
| --- | --- | --- | --- | --- |
| GBIF Backbone Taxonomy | 2023-08-28 | CC BY 4.0 | https://hosted-datasets.gbif.org/datasets/backbone/README.html | Reference taxonomy; vernacular names as a fallback, only from CC0 / CC BY / CC BY-SA source datasets. Citation: GBIF Secretariat (2023). GBIF Backbone Taxonomy. Checklist dataset https://doi.org/10.15468/39omei |
| GBIF occurrence counts | API snapshot recorded in `data/occurrences/manifest.json` | Aggregated counts only (facts, no record stored); records themselves are CC0 / CC BY / CC BY-NC per dataset | https://www.gbif.org/developer/occurrence | Number of photographed human observations per species, to choose the reference set. Citation: GBIF.org (snapshot date), GBIF Occurrence Search https://api.gbif.org/v1/occurrence/search |
| Natural Earth admin-0 countries, 1:50m | v5.1.2 | Public domain | https://www.naturalearthdata.com/about/terms-of-use/ | Continent of each evaluation photo |
| iNaturalist open data | snapshot recorded in `data/eval/<name>/manifest.json` and `data/inat-photos/manifest.json` | Metadata CC0; photos per photo: CC0 or CC BY for the evaluation set, CC0, CC BY or CC BY-SA for the reference photos | https://github.com/inaturalist/inaturalist-open-data | Evaluation set and reference photos shown in the app (URL and attribution only), author and license kept per photo. Downloaded from the AWS open data bucket, never the website API |
| Wikimedia Commons | API snapshot recorded in `data/commons/manifest.json` | Per file: CC0, public domain, CC BY or CC BY-SA (any version); other files rejected | https://commons.wikimedia.org/wiki/Commons:Licensing | One reference photo per species, the image (P18) of its Wikidata item; URL, author, license and file page kept per photo |
| Wikidata | WDQS snapshot recorded in `data/wikidata/manifest.json` | CC0 1.0 | https://www.wikidata.org/wiki/Wikidata:Licensing | Primary source of vernacular names (P1843) and labels, matched on GBIF taxon key (P846); species images (P18) |

## Python dependencies (runtime)

| Name | Version | License | URL |
| --- | --- | --- | --- |
| httpx | >= 0.28 | BSD-3-Clause | https://github.com/encode/httpx |
| NumPy | >= 2.1 | BSD-3-Clause | https://github.com/numpy/numpy |
| ONNX Runtime | >= 1.20 | MIT | https://github.com/microsoft/onnxruntime |
| Pillow | >= 11.0 | MIT-CMU | https://github.com/python-pillow/Pillow |
| Polars | >= 1.20 | MIT | https://github.com/pola-rs/polars |
| Typer | >= 0.15 | MIT | https://github.com/fastapi/typer |

## Python dependencies (import time only: ONNX export, text embeddings, evaluation)

Never installed in the runtime image. The CUDA libraries are only used on the machine that runs
the import or the evaluation; they are not redistributed by this project.

| Name | Version | License | URL |
| --- | --- | --- | --- |
| PyTorch (CUDA build from PyPI, or CPU build) | >= 2.5 | BSD-3-Clause | https://github.com/pytorch/pytorch |
| torchvision | >= 0.20 | BSD-3-Clause | https://github.com/pytorch/vision |
| Triton (CUDA build only) | pulled by PyTorch | MIT | https://github.com/triton-lang/triton |
| NVIDIA CUDA runtime libraries (`nvidia-*`, `cuda-*` wheels, CUDA build only) | pulled by PyTorch | NVIDIA Software License Agreement (proprietary, redistributable, no NC clause) | https://docs.nvidia.com/cuda/eula/ |
| OpenCLIP | >= 2.29 | MIT | https://github.com/mlfoundations/open_clip |
| ONNX | >= 1.17 | Apache-2.0 | https://github.com/onnx/onnx |
| Shapely | >= 2.0 | BSD-3-Clause | https://github.com/shapely/shapely |

## Python dependencies (development)

| Name | Version | License | URL |
| --- | --- | --- | --- |
| pytest | >= 8.3 | MIT | https://github.com/pytest-dev/pytest |
| Ruff | >= 0.9 | MIT | https://github.com/astral-sh/ruff |
| hatchling | >= 1.27 | MIT | https://github.com/pypa/hatch |
