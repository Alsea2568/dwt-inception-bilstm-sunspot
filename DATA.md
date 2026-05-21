# Data Notes

## Main files

### `sunspot_13_month_del.csv`

Purpose:

- primary 13-month smoothed SSN dataset used for the original notebook-consistent pipeline

Key columns used by `notebook_wavelet_pipeline.py`:

- date column: `Date (13_month)`
- value column: `Monthly mean total sunspot number`

Observed range in this workspace:

- first row date: `1749-07-01`
- last row date: `2024-10-01`
- row count: `3304`

## `sunspot_13_month_del_new.csv`

Purpose:

- updated 13-month smoothed SSN dataset used for latest recursive forecasting

Key columns:

- date column: `Date (13_month)`
- value column: `Monthly mean total sunspot number`

Observed range in this workspace:

- first row date: `1750-05-01`
- last row date: `2025-08-01`
- row count: `3304`

## `sunspot_monthly.csv`

Purpose:

- monthly SSN reference dataset
- useful when contrasting monthly values and smoothed values

Key columns:

- date column: `Date (month)`
- value column: `Monthly mean total sunspot number`

## Source note

These files are local working copies derived from the standard monthly and smoothed sunspot number records distributed by WDC-SILSO, Royal Observatory of Belgium, Brussels.

For publication or public GitHub release, document clearly whether each CSV is:

- a direct copy of the source table
- a filtered slice
- or a locally re-aligned / cleaned version used by the notebook workflow

## Important modeling detail

The main pipeline uses the 13-month smoothed SSN file as the modeling target:

- `notebook_wavelet_pipeline.py` defaults to `sunspot_13_month_del.csv`
- the main target column is still named `Monthly mean total sunspot number`
- despite the column name, in this workflow it represents the smoothed series file being modeled

That naming mismatch should be explained in the paper supplement or GitHub README so users do not assume the pipeline is fitting raw monthly values.

