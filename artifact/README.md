# Synthetic teaching artifact

This directory contains a CPU-only demonstration of the preprocessing and
readout ideas used by the thesis. It uses synthetic NIfTI volumes only.

| File | Purpose |
|---|---|
| `demo_nifti_patches.py` | Synthetic NIfTI reading, RAS reorientation, estimated translation, simple bias estimation, brain-range normalisation, resampling, and patch extraction |
| `demo_pipeline.py` | Nested cross-validated linear readout on synthetic multi-contrast features |
| `verify_v9_numbers.py` | Checks selected aggregate values against the published JSON summaries |
| `requirements.txt` | Minimal demonstration dependencies |

The simplified estimators are educational examples, not implementations of
the clinical preprocessing pipeline. Synthetic scores are not clinical
results. Full training and feature extraction require authorised datasets,
clinical cohorts, and official RadFM weights, none of which are included.

## Run

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python demo_pipeline.py
python verify_v9_numbers.py
```
