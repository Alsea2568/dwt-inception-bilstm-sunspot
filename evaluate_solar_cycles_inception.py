import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd

from notebook_wavelet_pipeline import WaveletNotebookPipeline, calculate_statistics


SOLAR_CYCLE_STARTS = [
    (1, "1755-02-28"),
    (2, "1766-06-30"),
    (3, "1775-06-30"),
    (4, "1784-09-30"),
    (5, "1798-04-30"),
    (6, "1810-07-31"),
    (7, "1823-05-31"),
    (8, "1833-11-30"),
    (9, "1843-07-31"),
    (10, "1855-12-31"),
    (11, "1867-03-31"),
    (12, "1878-12-31"),
    (13, "1890-03-31"),
    (14, "1902-01-31"),
    (15, "1913-07-31"),
    (16, "1923-08-31"),
    (17, "1933-09-30"),
    (18, "1944-02-29"),
    (19, "1954-04-30"),
    (20, "1964-10-31"),
    (21, "1976-03-31"),
    (22, "1986-09-30"),
    (23, "1996-08-31"),
    (24, "2008-12-31"),
    (25, "2019-12-31"),
]


def build_cycle_table(series: pd.Series) -> pd.DataFrame:
    rows = []
    for i, (cycle_num, start_str) in enumerate(SOLAR_CYCLE_STARTS[:-1]):
        start = pd.Timestamp(start_str)
        next_start = pd.Timestamp(SOLAR_CYCLE_STARTS[i + 1][1])
        end = next_start - pd.offsets.MonthEnd(1)
        if start < series.index[0] or start > series.index[-1]:
            continue
        end = min(end, series.index[-1])
        rows.append(
            {
                "Cycle": cycle_num,
                "Start": start,
                "End": end,
                "Months": int(len(series.loc[start:end])),
            }
        )
    return pd.DataFrame(rows)


def evaluate_one_step_by_cycle(
    pipeline: WaveletNotebookPipeline,
    cycles_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    detail_frames: List[pd.DataFrame] = []
    first_valid_date = pipeline.one_step_predictions().iloc[0]["Date"]

    for row in cycles_df.itertuples(index=False):
        if row.End < first_valid_date:
            summary_rows.append(
                {
                    "Cycle": row.Cycle,
                    "Start": row.Start,
                    "End": row.End,
                    "Months": row.Months,
                    "Available": False,
                    "Reason": "insufficient_history_for_window",
                }
            )
            continue

        start = max(pd.Timestamp(row.Start), pd.Timestamp(first_valid_date))
        pred_df = pipeline.one_step_predictions(
            start_date=str(start.date()),
            end_date=str(pd.Timestamp(row.End).date()),
        )
        if pred_df.empty:
            summary_rows.append(
                {
                    "Cycle": row.Cycle,
                    "Start": row.Start,
                    "End": row.End,
                    "Months": row.Months,
                    "Available": False,
                    "Reason": "empty_prediction_range",
                }
            )
            continue

        metrics = calculate_statistics(pred_df["Original"].values, pred_df["Final_Pred_All"].values)
        summary_rows.append(
            {
                "Cycle": row.Cycle,
                "Start": row.Start,
                "End": row.End,
                "Months": int(len(pred_df)),
                "Available": True,
                **metrics,
            }
        )
        pred_df = pred_df.copy()
        pred_df["Cycle"] = row.Cycle
        detail_frames.append(pred_df)

    return pd.DataFrame(summary_rows), pd.concat(detail_frames, ignore_index=True)


def evaluate_recursive_by_cycle(
    pipeline: WaveletNotebookPipeline,
    full_series: pd.Series,
    cycles_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    detail_frames: List[pd.DataFrame] = []
    max_window = max(spec.window_size for spec in pipeline.config.components.values())

    for row in cycles_df.itertuples(index=False):
        history_end = pd.Timestamp(row.Start) - pd.offsets.MonthEnd(1)
        history_series = full_series.loc[:history_end]
        actual_series = full_series.loc[pd.Timestamp(row.Start) : pd.Timestamp(row.End)]
        if len(history_series) < max_window:
            summary_rows.append(
                {
                    "Cycle": row.Cycle,
                    "Start": row.Start,
                    "End": row.End,
                    "Months": row.Months,
                    "Available": False,
                    "Reason": "insufficient_history_for_window",
                }
            )
            continue

        forecast_df = pipeline.recursive_forecast(months=int(len(actual_series)), data_file=None)
        # recursive_forecast uses pipeline.original_series by default; replace by local history rollout
        components = pipeline.wavelet_decompose(history_series.values)
        future_parts = {}
        for name, spec in pipeline.config.components.items():
            scaled = pipeline.scalers[name].transform(components[name].reshape(-1, 1)).flatten()
            initial_window = scaled[-spec.window_size :]
            pred_scaled = pipeline._recursive_predict_scaled(pipeline.models[name], initial_window, len(actual_series))
            pred = pipeline.scalers[name].inverse_transform(pred_scaled).flatten()
            future_parts[name] = pred

        future_dates = pd.date_range(
            start=history_series.index[-1] + pd.DateOffset(months=1),
            periods=len(actual_series),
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
        forecast_df["Original"] = actual_series.values
        metrics = calculate_statistics(forecast_df["Original"].values, forecast_df["Final_Pred_All"].values)
        summary_rows.append(
            {
                "Cycle": row.Cycle,
                "Start": row.Start,
                "End": row.End,
                "Months": int(len(actual_series)),
                "Available": True,
                **metrics,
            }
        )
        forecast_df["Cycle"] = row.Cycle
        detail_frames.append(forecast_df)

    return pd.DataFrame(summary_rows), pd.concat(detail_frames, ignore_index=True)


def make_summary_plot(
    one_step_summary: pd.DataFrame,
    recursive_summary: pd.DataFrame,
    output_png: Path,
) -> None:
    one_ok = one_step_summary[one_step_summary["Available"] == True].copy()
    rec_ok = recursive_summary[recursive_summary["Available"] == True].copy()

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(one_ok["Cycle"], one_ok["RMSE"], marker="o", label="One-step RMSE (output=1)", color="#1f77b4")
    axes[0].plot(rec_ok["Cycle"], rec_ok["RMSE"], marker="o", label="Recursive RMSE (output=12 model)", color="#d62728")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(one_ok["Cycle"], one_ok["R2"], marker="o", label="One-step R2", color="#1f77b4")
    axes[1].plot(rec_ok["Cycle"], rec_ok["R2"], marker="o", label="Recursive R2", color="#d62728")
    axes[1].set_xlabel("Solar Cycle")
    axes[1].set_ylabel("R²")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.suptitle("Cycle-by-Cycle Evaluation: DWT-InceptionCNN-BiLSTM")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_cycle_grid_plot(
    one_step_detail: pd.DataFrame,
    recursive_detail: pd.DataFrame,
    output_png: Path,
) -> None:
    cycles = sorted(set(one_step_detail["Cycle"]).intersection(set(recursive_detail["Cycle"])))
    ncols = 3
    nrows = (len(cycles) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.2 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for ax, cycle in zip(axes_flat, cycles):
        one_df = one_step_detail[one_step_detail["Cycle"] == cycle].copy()
        rec_df = recursive_detail[recursive_detail["Cycle"] == cycle].copy()
        months = range(1, len(rec_df) + 1)
        ax.plot(months, rec_df["Original"], color="black", linewidth=1.4, label="Actual")
        ax.plot(months[: len(one_df)], one_df["Final_Pred_All"], color="#1f77b4", linewidth=1.2, label="One-step")
        ax.plot(months, rec_df["Final_Pred_All"], color="#d62728", linewidth=1.2, label="Recursive")
        ax.set_title(f"Cycle {cycle}")
        ax.grid(True, alpha=0.2)

    for ax in axes_flat[len(cycles) :]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Per-Cycle Actual vs One-step vs Recursive", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    output_dir = Path("artifacts/solar_cycle_inception_eval")
    output_dir.mkdir(parents=True, exist_ok=True)

    one_step_ckpt = "artifacts/notebook_wavelet_pipeline_400ep.pt"
    recursive_ckpt = "artifacts/notebook_wavelet_pipeline_hybrid_approx12_400ep.pt"

    one_step_pipe = WaveletNotebookPipeline.load(one_step_ckpt)
    recursive_pipe = WaveletNotebookPipeline.load(recursive_ckpt)
    full_series = one_step_pipe.original_series
    if full_series is None:
        raise RuntimeError("Original series missing from one-step checkpoint.")

    cycles_df = build_cycle_table(full_series)
    one_step_summary, one_step_detail = evaluate_one_step_by_cycle(one_step_pipe, cycles_df)
    recursive_summary, recursive_detail = evaluate_recursive_by_cycle(recursive_pipe, full_series, cycles_df)

    one_step_summary.to_csv(output_dir / "solar_cycle_onestep_summary.csv", index=False, encoding="utf-8-sig")
    one_step_detail.to_csv(output_dir / "solar_cycle_onestep_detail.csv", index=False, encoding="utf-8-sig")
    recursive_summary.to_csv(output_dir / "solar_cycle_recursive_summary.csv", index=False, encoding="utf-8-sig")
    recursive_detail.to_csv(output_dir / "solar_cycle_recursive_detail.csv", index=False, encoding="utf-8-sig")

    make_summary_plot(
        one_step_summary=one_step_summary,
        recursive_summary=recursive_summary,
        output_png=output_dir / "solar_cycle_summary_metrics.png",
    )
    make_cycle_grid_plot(
        one_step_detail=one_step_detail,
        recursive_detail=recursive_detail,
        output_png=output_dir / "solar_cycle_cyclegrid.png",
    )

    available_one = one_step_summary[one_step_summary["Available"] == True]
    available_rec = recursive_summary[recursive_summary["Available"] == True]
    payload = {
        "cycle_boundary_source": "SILSO/SIDC minima months",
        "one_step_checkpoint": one_step_ckpt,
        "recursive_checkpoint": recursive_ckpt,
        "one_step_overall_means": {
            "RMSE_mean": float(available_one["RMSE"].mean()),
            "MAE_mean": float(available_one["MAE"].mean()),
            "MAPE_mean": float(available_one["MAPE"].mean()),
            "R2_mean": float(available_one["R2"].mean()),
        },
        "recursive_overall_means": {
            "RMSE_mean": float(available_rec["RMSE"].mean()),
            "MAE_mean": float(available_rec["MAE"].mean()),
            "MAPE_mean": float(available_rec["MAPE"].mean()),
            "R2_mean": float(available_rec["R2"].mean()),
        },
    }
    (output_dir / "solar_cycle_eval_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
