# Phase 0 evaluation: BioCLIP 2 zero-shot identification

Phase 0 gate (roadmap): top-1 / top-5 accuracy measured, display thresholds calibrated.

## Summary

- On what people actually photograph (random iNaturalist observations since 2025), BioCLIP 2
  finds the right species first **76.6%** of the time and in the top 5 **89.8%** of the time,
  with a reference set of 87,849 species (all regions).
- Across the tree of life (one photo per species, rare species included), it reaches 43.0%
  top-1 and 64.5% top-5; birds do best, amphibians, fishes and molluscs worst; Asia and South
  America trail Europe and North America.
- Scores are well calibrated. With the scoping-document thresholds, 58% of real photos get one
  preselected species, right 96% of the time.
- Defaults chosen: reference threshold 20 photographed observations, display thresholds
  0.80 / gap 0.30 / 0.40, temperature 0.86, fp32 encoder (int8 as an option).

Measured on 2026-12-03. Raw reports (JSON) are in [`evaluation/`](evaluation/).

## Setup

| Item | Value |
| --- | --- |
| Model | BioCLIP 2, `imageomics/bioclip-2` revision `2957b322090f9cb17ae72c71981c7218a28d81e0`, used as published |
| Image encoder | ONNX export, fp32 (parity with PyTorch: cosine 0.9999999); int8 dynamic quantization measured separately |
| Text prompts | `a photo of <kingdom ... genus species> with common name <English name>.` (`taxonomic_common`) |
| Reference set | GBIF Backbone 2023-08-28 animal species with at least N photographed human observations on GBIF (threshold N compared below; default 20 = 87,849 species), hybrids excluded |
| Scores | softmax over the whole reference set of `100 * cosine / T`, T fitted on the calibration half (NLL) |
| Evaluation photos | iNaturalist open data (AWS bucket, snapshot 2026-11-27): research grade, observed on or after 2025-01-01 (after the TreeOfLife-200M training data: GBIF snapshot 2024-05-01, EOL accessed up to August 2024), first photo of the observation, CC0 or CC BY only |
| Taxon matching | iNaturalist name to GBIF species, exact name then GBIF synonyms; ambiguous names dropped |

Two evaluation sets answer two questions:

- **Stratified** (`inat-2025`, 7,584 photos, 7,467 species): about 150 photos per display group
  and continent, at most one photo per species and per observer in each stratum. It measures
  the model across the tree of life and over-represents rare species on purpose.
- **Random** (`inat-2025-random`, 4,000 photos, 2,600 species): 60,000 eligible observations
  drawn uniformly, then 4,000 of those with a CC0 / CC BY first photo. It measures what a user
  gets on what people actually photograph (insects and birds make up 79% of it, Europe and
  North America 77%).

Each set is split in two halves: calibration (temperature fit) and test (all figures below).

## Reference threshold

Stratified set, test half (3,797 photos). "Weighted" re-weights each photo by how often its
species is observed (eligible iNaturalist observations), an estimate of the random-observation
accuracy; its effective sample size is only about 121 photos, so it is indicative only (see the
random set for the direct measurement).

| Min. photo observations | Species | In reference | Top-1 | Top-5 | Top-1 weighted | Top-5 weighted | T | ECE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 255,976 | 92.3% | 38.7% | 60.9% | 76.2% | 90.1% | 1.00 | 0.035 |
| 5 | 150,423 | 89.5% | 40.6% | 63.7% | 76.9% | 90.5% | 1.01 | 0.028 |
| **20 (default)** | **87,849** | **81.9%** | **43.0%** | **64.5%** | **78.4%** | **91.2%** | **0.99** | **0.058** |
| 100 | 43,091 | 55.8% | 36.8% | 49.6% | 79.3% | 91.7% | 0.98 | 0.201 |

Photos of species outside the reference set count as misses: a user would get a wrong answer.

**Decision: keep 20.** It gives the best top-1 and top-5 on the stratified set. A threshold of
100 gains about one point on common species but loses 44% of the test species and its scores
are badly calibrated (ECE 0.20). Lower thresholds add confusion between close species faster
than they add coverage.

### By display group (threshold 20, stratified test half)

| Group | Photos | In reference | Top-1 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| Birds | 460 | 93.9% | 68.3% | 83.9% |
| Insects | 456 | 80.3% | 48.7% | 69.1% |
| Mammals | 411 | 86.4% | 45.3% | 68.9% |
| Reptiles | 442 | 86.2% | 42.5% | 65.8% |
| Arachnids | 434 | 74.9% | 37.8% | 57.8% |
| Molluscs | 415 | 74.7% | 36.9% | 59.8% |
| Other invertebrates | 437 | 76.2% | 35.7% | 57.7% |
| Fishes | 427 | 79.4% | 35.6% | 56.2% |
| Amphibians | 315 | 84.8% | 31.4% | 58.1% |

### By continent (threshold 20, stratified test half)

| Continent | Photos | In reference | Top-1 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| North America | 675 | 89.6% | 49.8% | 72.9% |
| Europe | 613 | 86.3% | 46.2% | 67.9% |
| Oceania | 595 | 83.9% | 46.1% | 65.9% |
| Africa | 531 | 74.4% | 43.1% | 62.0% |
| South America | 658 | 77.8% | 37.2% | 61.4% |
| Asia | 675 | 78.7% | 37.2% | 57.0% |

Antarctica (10 photos) and remote islands (40) are too small to report.

## Display thresholds (stratified set)

The softmax scores are already well calibrated (fitted temperature 0.99, expected calibration
error 0.058), so temperature scaling barely changes them. The starting thresholds of the scoping
document hold (threshold 20, stratified test half; weighted figures in brackets):

| Band | Condition | Share of photos | Accuracy |
| --- | --- | ---: | ---: |
| High: one species preselected | top score >= 0.80 and gap to the 2nd >= 0.30 | 18% (56%) | top-1 right 90.0% (98.1%) |
| Medium: top 3 shown | top score >= 0.40 | 37% (26%) | right species in the top 3: 70.8% (89.9%) |
| Low: higher rank or manual search | top score < 0.40 | 45% (17%) | right species in the top 3: 35.9% (54.0%) |

Trade-off of the preselection threshold (gap >= 0.30):

| Top score >= | Share preselected | Top-1 accuracy |
| ---: | ---: | ---: |
| 0.50 | 40% (71%) | 71.8% (94.2%) |
| 0.60 | 33% (68%) | 77.8% (96.2%) |
| 0.70 | 25% (63%) | 83.7% (96.7%) |
| **0.80** | **18% (56%)** | **90.0% (98.1%)** |
| 0.90 | 11% (46%) | 96.3% (98.4%) |

**Decision: keep 0.80 / gap 0.30 / 0.40.** 0.80 keeps the preselection right 9 times out of 10
even on rare species.

## Random observations

Random set, test half (2,000 photos; 95% confidence interval about +/- 1.9 points on top-1).
This is the headline figure for users.

| Min. photo observations | Species | In reference | Top-1 | Top-3 | Top-5 | T | ECE (T = 1 / fitted) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **20 (default)** | **87,849** | **98.0%** | **76.6%** | **87.4%** | **89.8%** | **0.86** | **0.063 / 0.028** |
| 100 | 43,091 | 95.7% | 78.0% | 87.6% | 89.6% | 0.89 | 0.027 / 0.015 |

It confirms the weighted estimate of the stratified set (78.4% top-1, 91.2% top-5). On common
species the two thresholds are within the confidence interval; 20 still covers 2.3 points more
of what people photograph, and far more rare species: the default stays 20.

Display bands (threshold 20, fitted temperature):

| Band | Share of photos | Accuracy |
| --- | ---: | ---: |
| High: one species preselected (>= 0.80, gap >= 0.30) | 58.0% | top-1 right 96.3% |
| Medium: top 3 shown (>= 0.40) | 27.8% | right species in the top 3: 82.7% |
| Low: higher rank or manual search (< 0.40) | 14.2% | right species in the top 5: 58.1% |

By display group (threshold 20; small groups have wide intervals):

| Group | Photos | Top-1 | Top-5 | Preselected / right |
| --- | ---: | ---: | ---: | ---: |
| Insects | 889 | 80.4% | 92.0% | 61% / 96.9% |
| Birds | 685 | 78.2% | 90.1% | 66% / 95.6% |
| Arachnids | 68 | 79.4% | 94.1% | 51% / 94.3% |
| Reptiles | 69 | 73.9% | 92.7% | 38% / 96.2% |
| Mammals | 58 | 70.7% | 86.2% | 53% / 96.8% |
| Fishes | 65 | 61.5% | 81.5% | 37% / 100% |
| Molluscs | 58 | 60.3% | 77.6% | 33% / 94.7% |
| Other invertebrates | 63 | 57.1% | 79.4% | 27% / 100% |
| Amphibians | 45 | 55.6% | 77.8% | 36% / 93.8% |

By continent (threshold 20):

| Continent | Photos | Top-1 | Top-5 |
| --- | ---: | ---: | ---: |
| Europe | 737 | 80.2% | 91.9% |
| North America | 839 | 78.4% | 91.7% |
| Africa | 53 | 73.6% | 92.4% |
| Oceania | 125 | 72.0% | 86.4% |
| Asia | 139 | 64.0% | 76.3% |
| South America | 105 | 61.0% | 80.9% |

**Temperature.** The fitted temperature is 0.86 on the random set and 0.99 on the stratified
set. 0.86 is the one that matches real use; it halves the calibration error there (0.063 to
0.028) and moves more photos into the high band (51% to 58%) while it stays 96% right (97.7%
at T = 1). **Decision: the
service defaults to `DEXTERITE_TEMPERATURE=0.86`.**

## CPU performance (inference service)

ONNX Runtime CPU provider, 12 threads, one image at a time, after warm-up:

| Encoder | File | Median | p90 | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| fp32 | 1,216 MB | 0.33 s | 0.37 s | 2,040 MB |
| int8 (dynamic) | 306 MB | 0.10 s | 0.13 s | 664 MB |

Peak RSS covers the encoder only; the service also holds the text embeddings (87,849 x 768,
270 MB as float32).

Accuracy of the int8 encoder (threshold 20, stratified test half, same calibration procedure):

| Encoder | Top-1 | Top-5 | Top-1 weighted | Top-5 weighted | High band share / top-1 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 | 43.0% | 64.5% | 78.4% | 91.2% | 18% / 90.0% | 0.058 |
| int8 (dynamic) | 40.2% | 62.2% | 72.5% | 89.0% | 16% / 91.0% | 0.058 |

**Decision: fp32 by default.** int8 is 3x faster and uses a third of the memory, but loses about
3 points of top-1 on the stratified set (about 6 on common species). It stays an option for
hosts short on RAM; the preselection band remains reliable with it (91% right). Per-channel
or static quantization may recover part of the loss and has not been tried yet.

## Not measured yet

- "No animal" detection: needs a set of photos without animals.
- Geographic prior and taxonomic aggregation (scoping document, steps 4 and 5).
- Prompt variants (`taxonomic`, `scientific`); only `taxonomic_common` was measured.

## Reproduce

```sh
uv run dexterite import gbif && uv run dexterite import wikidata && uv run dexterite import names
uv run dexterite import occurrences && uv run dexterite import reference
uv run dexterite model export && uv run dexterite model embed && uv run dexterite model quantize
uv run dexterite eval build --snapshot 20261127
uv run dexterite eval build --snapshot 20261127 --name inat-2025-random --sampling random
uv run dexterite eval run --threshold 1 --threshold 5 --threshold 20 --threshold 100
uv run dexterite eval run --name inat-2025-random --threshold 20 --threshold 100
uv run dexterite eval run --threshold 20 --encoder image_encoder.int8.onnx
uv run dexterite model bench
```
