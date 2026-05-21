# SSF Sunspot Reproduction Package

This repository packages the main code, checkpoints, and datasets needed to reproduce the paper-style DWT-InceptionCNN-BiLSTM sunspot forecasting workflow used in this workspace.

The main release target is the original notebook-consistent pipeline:

`raw monthly / 13-month smoothed SSN -> DWT (db4, level=3) -> approx + detail3 + detail2 + detail1 -> per-component InceptionCNN-BiLSTM -> summed final forecast`

The repository also includes a stricter prefix-only DWT evaluation script to help assess potential DWT leakage in one-step evaluation.

## What Is Included

Primary code entrypoints:

- `notebook_wavelet_pipeline.py`
  - Main four-component DWT-InceptionCNN-BiLSTM training / validation / forecast entrypoint
- `strict_prefix_dwt_eval.py`
  - Prefix-only DWT one-step evaluation to reduce future-information leakage during evaluation
- `recursive_backtest_analysis.py`
  - Recursive backtesting on the test split and randomized start points
- `evaluate_solar_cycles_inception.py`
  - Solar-cycle-level one-step and recursive evaluation
- `plot_forecast_with_actuals.py`
  - Utility to overlay forecast curves with available actual observations

Primary checkpoints:

- `artifacts/notebook_wavelet_pipeline_400ep.pt`
  - Original one-month output pipeline checkpoint
- `artifacts/hybrid_approx_snapshots/notebook_wavelet_pipeline_hybrid_approx12_best.pt`
  - `best59` recursive checkpoint used for the cA-12 recursive model

Primary datasets:

- `sunspot_13_month_del.csv`
  - Main 13-month smoothed SSN dataset used for training and baseline validation
- `sunspot_13_month_del_new.csv`
  - Updated 13-month smoothed SSN dataset used for latest recursive forecasting
- `sunspot_monthly.csv`
  - Monthly SSN series for reference and data provenance

See [DATA.md](DATA.md) for field names, data boundaries, and source notes.

## Repository Policy

This package is organized for reproducibility, not for preserving every historical experiment in the workspace.

Recommended public release focus:

- Keep the five main entry scripts listed above
- Keep the two primary checkpoints listed above
- Keep the main smoothed datasets and reference monthly dataset
- Keep selected evaluation outputs that are cited in the paper or supplement

Recommended to exclude from a public GitHub release:

- Temporary fix scripts such as `fix_*`, `modified_*`, and one-off plotting variants
- The simplified `sunspot_predictor/` branch
- EMD / VMD experiment directories unrelated to the core DWT-InceptionCNN-BiLSTM paper line
- Large intermediate artifact dumps that are not cited in the manuscript

See [RELEASE_MANIFEST.md](RELEASE_MANIFEST.md) for a practical include / exclude checklist.

## Environment Setup

### Conda

```powershell
conda env create -f environment.yml
conda activate ssf-repro
```

### Pip

```powershell
python -m pip install -r requirements_minimal.txt
```

Validated local environment in this workspace:

- Python `3.10.13`
- `torch==2.8.0+cpu`
- `numpy==1.26.4`
- `pandas==2.3.2`
- `scikit-learn==1.7.2`
- `matplotlib==3.10.6`
- `PyWavelets==1.8.0`
- `scipy==1.15.3`
- `joblib==1.5.2`
- `tqdm==4.67.1`

## Git LFS

Large model weights should be tracked with Git LFS.

After cloning:

```powershell
git lfs pull
```

If `git lfs pull` is skipped, loading `.pt` checkpoints may fail because the downloaded files will only contain LFS pointer text instead of real model weights.

## Methodology Note: Original vs Strict Evaluation

### Default paper / notebook-consistent path

The default release path follows the original notebook behavior:

- full series is decomposed by DWT first
- decomposed components are then split by `8:1:1`
- this is the main path used by `notebook_wavelet_pipeline.py`

This matches the notebook and the main paper-style result path in this workspace.

### Strict evaluation path

`strict_prefix_dwt_eval.py` evaluates one-step predictions using only historical prefixes at each target time:

- for each target month `t`
- DWT is computed only from data up to `t-1`
- the model predicts the next point from that prefix-only decomposition

This reduces future-information leakage during evaluation. Because of this, strict-prefix metrics are typically more conservative than the notebook-consistent metrics.

## Core Commands

The commands below use `python ...` so they are portable across environments. On Windows + Conda, replace `python` with the exact environment interpreter if needed.

### 1. Validate the original one-month model

```powershell
python notebook_wavelet_pipeline.py validate --checkpoint artifacts/notebook_wavelet_pipeline_400ep.pt --mode validation --output artifacts/validation_predictions_400ep.csv --metrics-output artifacts/validation_metrics_400ep.json
```

### 2. Forecast with the `best59` cA-12 recursive model

```powershell
python notebook_wavelet_pipeline.py forecast --checkpoint artifacts/hybrid_approx_snapshots/notebook_wavelet_pipeline_hybrid_approx12_best.pt --data-file sunspot_13_month_del_new.csv --months 120 --output artifacts/forecast_120m_output12_best59_from_newdata.csv
```

### 3. Run strict prefix-only one-step evaluation on the test split

```powershell
python strict_prefix_dwt_eval.py --checkpoint artifacts/notebook_wavelet_pipeline_400ep.pt --mode test --output artifacts/strict_prefix_dwt_test_predictions.csv --metrics-output artifacts/strict_prefix_dwt_test_metrics.json
```

### 4. Run recursive backtest analysis

```powershell
python recursive_backtest_analysis.py --checkpoint artifacts/hybrid_approx_snapshots/notebook_wavelet_pipeline_hybrid_approx12_best.pt --data-file sunspot_13_month_del.csv --output-dir artifacts
```

## Checkpoint Roles

### `artifacts/notebook_wavelet_pipeline_400ep.pt`

- original one-month output model
- notebook-consistent four-component pipeline
- suitable for one-step validation and baseline recursive comparison

### `artifacts/hybrid_approx_snapshots/notebook_wavelet_pipeline_hybrid_approx12_best.pt`

- `best59` checkpoint from the cA-12 recursive branch
- used as the public `best59` recursive release model

Important note:

- this checkpoint is not the same as `artifacts/notebook_wavelet_pipeline_hybrid_approx12_400ep.pt`
- in this workspace, the `400ep` hybrid checkpoint was often more stable for long recursive backtests than `best59`
- `best59` is still included because it is the explicitly requested checkpoint variant

## Suggested Public Artifact Set

Minimum recommended public results:

- `artifacts/validation_metrics_400ep.json`
- `artifacts/validation_predictions_400ep.csv`
- `artifacts/strict_prefix_dwt_test_metrics.json`
- `artifacts/recursive_testset_backtest_metrics.json`
- `artifacts/recursive_testset_backtest.csv`
- `artifacts/solar_cycle_inception_eval/solar_cycle_onestep_summary.csv`
- `artifacts/solar_cycle_inception_eval/solar_cycle_recursive_summary.csv`

Optional supplement artifacts:

- selected `recursive_testset_*` comparison figures
- selected `solar_cycle_*` figures
- strict-split checkpoint and strict evaluation outputs

## Reproducibility Checklist

- Create a clean environment from `environment.yml` or `requirements_minimal.txt`
- Ensure Git LFS checkpoints are fully downloaded
- Run the four commands in the Core Commands section
- Confirm the output CSV / JSON files are produced
- Compare metrics and plots against the selected release artifacts
