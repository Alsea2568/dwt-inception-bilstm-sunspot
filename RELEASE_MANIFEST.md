# Recommended GitHub Release Manifest

This file is a practical checklist for preparing the public paper reproduction repository.

## Include

### Core scripts

- `notebook_wavelet_pipeline.py`
- `strict_prefix_dwt_eval.py`
- `recursive_backtest_analysis.py`
- `evaluate_solar_cycles_inception.py`
- `plot_forecast_with_actuals.py`

### Environment / documentation

- `README.md`
- `DATA.md`
- `environment.yml`
- `requirements_minimal.txt`
- `.gitattributes`
- `.gitignore`

### Main datasets

- `sunspot_13_month_del.csv`
- `sunspot_13_month_del_new.csv`
- `sunspot_monthly.csv`

### Main checkpoints

- `artifacts/notebook_wavelet_pipeline_400ep.pt`
- `artifacts/hybrid_approx_snapshots/notebook_wavelet_pipeline_hybrid_approx12_best.pt`

### Recommended selected result files

- `artifacts/validation_metrics_400ep.json`
- `artifacts/validation_predictions_400ep.csv`
- `artifacts/strict_prefix_dwt_test_metrics.json`
- `artifacts/strict_prefix_dwt_test_predictions.csv`
- `artifacts/recursive_testset_backtest_metrics.json`
- `artifacts/recursive_testset_backtest.csv`
- `artifacts/solar_cycle_inception_eval/solar_cycle_onestep_summary.csv`
- `artifacts/solar_cycle_inception_eval/solar_cycle_recursive_summary.csv`

## Optional supplement

- `artifacts/notebook_wavelet_pipeline_hybrid_approx12_400ep.pt`
- `artifacts/strict_split_dwt_inception_400ep.pt`
- selected `recursive_testset_*` comparison figures
- selected `solar_cycle_*` figures

## Exclude

### Non-core experiment branches

- `sunspot_predictor/`
- EMD / VMD experiment directories and archives

### Temporary or one-off scripts

- `fix_*`
- `modified_*`
- ad hoc plotting variants not cited in the paper

### Cache / IDE files

- `.venv/`
- `.idea/`
- `.cursor/`
- `__pycache__/`

## Final pre-publish checks

- confirm `git lfs track` is active for `*.pt`
- confirm the two public checkpoints download correctly after clone
- run the four README commands in a clean environment
- verify `README.md` and `DATA.md` agree with the actual CSV column names and date coverage
