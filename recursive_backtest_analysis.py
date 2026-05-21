import argparse
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_wavelet_pipeline import WaveletNotebookPipeline, calculate_statistics


def recursive_forecast_from_series(
    pipeline: WaveletNotebookPipeline,
    history_series: pd.Series,
    months: int,
) -> pd.DataFrame:
    components = pipeline.wavelet_decompose(history_series.values)
    future_parts: dict[str, np.ndarray] = {}

    for name, spec in pipeline.config.components.items():
        scaled = pipeline.scalers[name].transform(components[name].reshape(-1, 1)).flatten()
        initial_window = scaled[-spec.window_size :]
        pred_scaled = pipeline._recursive_predict_scaled(pipeline.models[name], initial_window, months)
        pred = pipeline.scalers[name].inverse_transform(pred_scaled).flatten()
        future_parts[name] = pred

    future_dates = pd.date_range(
        start=history_series.index[-1] + pd.DateOffset(months=1),
        periods=months,
        freq="ME",
    )
    forecast_df = pd.DataFrame(
        {
            "Date": future_dates,
            "Approx_Pred": future_parts["approx"],
            "Detail3_Pred": future_parts["detail3"],
            "Detail2_Pred": future_parts["detail2"],
            "Detail1_Pred": future_parts["detail1"],
        }
    )
    forecast_df["Final_Pred_All"] = (
        forecast_df["Approx_Pred"]
        + forecast_df["Detail3_Pred"]
        + forecast_df["Detail2_Pred"]
        + forecast_df["Detail1_Pred"]
    )
    return forecast_df


def compare_forecast_to_actual(
    forecast_df: pd.DataFrame,
    full_series: pd.Series,
) -> tuple[pd.DataFrame, dict[str, float]]:
    actual_df = full_series.rename("Actual").reset_index().rename(columns={"Date": "Date"})
    merged = forecast_df.merge(actual_df, on="Date", how="left")
    valid = merged.dropna(subset=["Actual"]).copy()
    metrics = calculate_statistics(valid["Actual"].values, valid["Final_Pred_All"].values)
    return merged, metrics


def build_testset_backtest(
    pipeline: WaveletNotebookPipeline,
    full_series: pd.Series,
    output_dir: Path,
) -> dict[str, object]:
    train_len, val_len, test_len = pipeline.get_split_lengths(len(full_series))
    test_start_idx = train_len + val_len
    test_start_date = full_series.index[test_start_idx]
    history_series = full_series.iloc[:test_start_idx]

    forecast_df = recursive_forecast_from_series(pipeline, history_series, test_len)
    merged, metrics = compare_forecast_to_actual(forecast_df, full_series)

    csv_path = output_dir / "recursive_testset_backtest.csv"
    png_path = output_dir / "recursive_testset_backtest.png"
    metrics_path = output_dir / "recursive_testset_backtest_metrics.json"

    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(14, 6))
    hist_tail = history_series.tail(240)
    plt.plot(hist_tail.index, hist_tail.values, label="History Tail", color="#1f77b4", linewidth=1.8)
    plt.plot(merged["Date"], merged["Final_Pred_All"], label="Recursive Forecast", color="#d62728", linewidth=2.2)
    plt.plot(merged["Date"], merged["Actual"], label="Actual Test Set", color="#2ca02c", linewidth=2.0, linestyle="--")
    plt.axvline(history_series.index[-1], color="black", linestyle="--", linewidth=1.1, alpha=0.75, label="Forecast Start")
    plt.title("Recursive Backtest on Full Test Split")
    plt.xlabel("Date")
    plt.ylabel("Sunspot Number")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close()

    payload = {
        "test_start_date": str(test_start_date.date()),
        "test_end_date": str(full_series.index[-1].date()),
        "months": int(test_len),
        "metrics": metrics,
        "csv": str(csv_path),
        "plot": str(png_path),
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def assign_phase_buckets(series: pd.Series, candidate_indices: list[int]) -> dict[int, str]:
    values = series.iloc[candidate_indices]
    q1, q2 = values.quantile([0.33, 0.66]).tolist()
    buckets: dict[int, str] = {}

    for idx in candidate_indices:
        value = float(series.iloc[idx])
        delta_12 = float(series.iloc[idx] - series.iloc[idx - 12])
        level = "low" if value <= q1 else "mid" if value <= q2 else "high"
        direction = "rising" if delta_12 >= 0 else "falling"
        buckets[idx] = f"{level}_{direction}"
    return buckets


def pick_diverse_start_indices(
    series: pd.Series,
    horizon: int,
    count: int,
    seed: int,
    min_gap_months: int = 48,
) -> list[tuple[int, str]]:
    rng = random.Random(seed)
    max_window = max(spec.window_size for spec in WaveletNotebookPipeline().config.components.values())
    candidate_indices = list(range(max_window, len(series) - horizon))
    bucket_map = assign_phase_buckets(series, candidate_indices)

    grouped: dict[str, list[int]] = {}
    for idx, bucket in bucket_map.items():
        grouped.setdefault(bucket, []).append(idx)
    for indices in grouped.values():
        rng.shuffle(indices)

    selected: list[int] = []

    def is_far_enough(candidate: int) -> bool:
        return all(abs(candidate - existing) >= min_gap_months for existing in selected)

    for bucket in sorted(grouped):
        for idx in grouped[bucket]:
            if is_far_enough(idx):
                selected.append(idx)
                break
        if len(selected) >= count:
            break

    remaining = candidate_indices[:]
    rng.shuffle(remaining)
    for idx in remaining:
        if len(selected) >= count:
            break
        if is_far_enough(idx):
            selected.append(idx)

    selected = sorted(selected[:count])
    return [(idx, bucket_map[idx]) for idx in selected]


def build_random_start_backtests(
    pipeline: WaveletNotebookPipeline,
    full_series: pd.Series,
    output_dir: Path,
    horizon: int,
    count: int,
    seed: int,
) -> dict[str, object]:
    selections = pick_diverse_start_indices(full_series, horizon=horizon, count=count, seed=seed)
    rows: list[dict[str, object]] = []
    detail_frames: list[pd.DataFrame] = []

    ncols = 2
    nrows = math.ceil(len(selections) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 4.5 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for plot_idx, (start_idx, phase_bucket) in enumerate(selections):
        history_series = full_series.iloc[:start_idx]
        forecast_df = recursive_forecast_from_series(pipeline, history_series, horizon)
        merged, metrics = compare_forecast_to_actual(forecast_df, full_series)

        start_date = merged["Date"].iloc[0]
        end_date = merged["Date"].iloc[-1]
        rows.append(
            {
                "Start_Date": str(start_date.date()),
                "End_Date": str(end_date.date()),
                "Phase_Bucket": phase_bucket,
                "History_End_Value": float(history_series.iloc[-1]),
                "First_Pred_Value": float(merged["Final_Pred_All"].iloc[0]),
                "MSE": metrics["MSE"],
                "RMSE": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "R2": metrics["R2"],
                "MAPE": metrics["MAPE"],
                "Correlation": metrics["Correlation"],
            }
        )

        merged = merged.copy()
        merged["Start_Date"] = str(start_date.date())
        merged["Phase_Bucket"] = phase_bucket
        detail_frames.append(merged)

        ax = axes_flat[plot_idx]
        hist_tail = history_series.tail(180)
        ax.plot(hist_tail.index, hist_tail.values, color="#1f77b4", linewidth=1.4, label="History Tail")
        bridge_dates = [history_series.index[-1], merged["Date"].iloc[0]]
        bridge_values = [history_series.iloc[-1], merged["Final_Pred_All"].iloc[0]]
        ax.plot(bridge_dates, bridge_values, color="#d62728", linewidth=1.4)
        ax.plot(merged["Date"], merged["Final_Pred_All"], color="#d62728", linewidth=1.8, label="Recursive Forecast")
        ax.plot(merged["Date"], merged["Actual"], color="#2ca02c", linewidth=1.6, linestyle="--", label="Actual")
        ax.axvline(history_series.index[-1], color="black", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.set_title(f"{start_date.date()} | {phase_bucket} | RMSE {metrics['RMSE']:.2f}")
        ax.grid(True, alpha=0.25)

    for idx in range(len(selections), len(axes_flat)):
        axes_flat[idx].axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Recursive Backtests from 10 Diverse Start Points", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    summary_df = pd.DataFrame(rows).sort_values("Start_Date")
    detail_df = pd.concat(detail_frames, ignore_index=True)
    summary_path = output_dir / "recursive_random10_summary.csv"
    detail_path = output_dir / "recursive_random10_detail.csv"
    plot_path = output_dir / "recursive_random10_grid.png"
    metrics_path = output_dir / "recursive_random10_summary_metrics.json"

    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    aggregate = {
        "seed": seed,
        "horizon_months": horizon,
        "count": len(summary_df),
        "rmse_mean": float(summary_df["RMSE"].mean()),
        "rmse_median": float(summary_df["RMSE"].median()),
        "rmse_max": float(summary_df["RMSE"].max()),
        "mae_mean": float(summary_df["MAE"].mean()),
        "r2_mean": float(summary_df["R2"].mean()),
        "summary_csv": str(summary_path),
        "detail_csv": str(detail_path),
        "plot": str(plot_path),
    }
    metrics_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run recursive backtest analyses for the wavelet notebook pipeline.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-file", default="sunspot_13_month_del.csv")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--random-count", type=int, default=10)
    parser.add_argument("--random-horizon", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = WaveletNotebookPipeline.load(args.checkpoint)
    full_series = pipeline.load_series(args.data_file)

    testset_payload = build_testset_backtest(pipeline, full_series, output_dir)
    random_payload = build_random_start_backtests(
        pipeline=pipeline,
        full_series=full_series,
        output_dir=output_dir,
        horizon=args.random_horizon,
        count=args.random_count,
        seed=args.seed,
    )

    print(json.dumps({"testset": testset_payload, "random10": random_payload}, indent=2))


if __name__ == "__main__":
    main()
