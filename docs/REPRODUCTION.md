# Reproduction guide

## Public demonstration

The `artifact/` directory provides a self-contained synthetic NIfTI pipeline. It demonstrates reading, reorientation, simple bias and translation estimates, normalisation, patch extraction, and nested cross-validated readout without using patient data or RadFM.

```bash
cd artifact
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python demo_pipeline.py
python verify_v9_numbers.py
```

## Full study

The full study has two stages:

1. adapt the RadFM 3D vision encoder with the scripts in `training/`;
2. freeze the resulting features and run readouts and diagnostics from `evaluation/` and `analysis/`.

The full workflow needs authorised copies of the source datasets, the official RadFM weights, and a GPU. Configure local paths in a private environment; do not commit them. The scripts intentionally use placeholders rather than project-specific server paths.

Aggregate outputs used by the thesis are stored under `results/`. Figure helpers in `figures/` consume aggregate outputs or authorised local analysis outputs. Exact environment versions and hardware details are reported in the thesis appendix.

## Reproducibility limits

Because restricted images, weights, manifests, and subject-level outputs are not redistributed, a clean third party can run the synthetic artifact and inspect all aggregate results but cannot retrain the complete model from this repository alone.
