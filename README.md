# Learning a General-Purpose Brain Embedding from Multi-Contrast MRI

This repository contains the reproducibility materials for the thesis **Learning a General-Purpose Brain Embedding from Multi-Contrast MRI** (AIS5281, National University of Singapore, November 2026).

It contains source code, aggregate results, figure helpers, and a CPU-only synthetic teaching artifact. It is intentionally safe for public release.

## What is included

| Directory | Contents |
|---|---|
| `training/` | Self-supervised adaptation and feature-processing code |
| `evaluation/` | Frozen-embedding clinical and cross-contrast readout code |
| `analysis/` | Representation diagnostics and statistical summaries |
| `figures/` | Figure-generation and text-number consistency helpers |
| `results/` | Aggregate JSON results only |
| `artifact/` | Synthetic NIfTI preprocessing and nested-readout demonstration |
| `docs/` | Data, privacy, and reproduction notes |

## What is deliberately excluded

This repository does not contain MRI images, clinical records, model weights, participant manifests, participant identifiers, per-participant embeddings, per-participant predictions, or private server paths. The original data sources and licensed subsets must be obtained from their respective providers.

The aggregate results in `results/` contain group-level counts and metrics. They are not a substitute for access to the underlying data.

## Reproducibility levels

### Public, CPU-only demonstration

The synthetic artifact runs without MRI data or RadFM weights:

```bash
cd artifact
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python demo_pipeline.py
python verify_v9_numbers.py
```

### Full analysis

Full analysis requires the licensed FOMO300K subset, the relevant clinical cohorts, official RadFM weights, a GPU, and locally configured paths. See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). The published scripts are provided for transparency and reproducibility by authorised users; they do not download restricted data.

## Version and citation

The materials correspond to thesis version `thesis-v10`. Please cite the thesis and use the repository version recorded in [`VERSION`](VERSION).

See [`CITATION.cff`](CITATION.cff) and [`docs/DATA_AND_PRIVACY.md`](docs/DATA_AND_PRIVACY.md).

## License

Code and documentation are released under the MIT License. Dataset terms, clinical cohort terms, RadFM terms, and any third-party resources remain governed by their original licences.
