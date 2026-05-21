import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_history(history_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(history_csv)
    df["Date"] = pd.to_datetime(df["Date (13_month)"], format="mixed")
    df["Date"] = df["Date"].dt.to_period("M").dt.to_timestamp("M")
    df["Value"] = pd.to_numeric(df["Monthly mean total sunspot number"], errors="coerce")
    df = df.sort_values("Date")[["Date", "Value"]].dropna()
    return df


def load_forecast(forecast_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(forecast_csv)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Date"] = df["Date"].dt.to_period("M").dt.to_timestamp("M")
    return df.sort_values("Date")


def build_plot(
    full_history_csv: Path,
    truncated_history_csv: Path,
    forecast_csv: Path,
    output_png: Path,
    output_compare_csv: Path | None,
    history_tail_months: int,
) -> None:
    full_hist = load_history(full_history_csv)
    trunc_hist = load_history(truncated_history_csv)
    forecast = load_forecast(forecast_csv)

    compare = forecast.merge(
        full_hist.rename(columns={"Value": "Actual"}),
        on="Date",
        how="left",
    )

    hist_recent = trunc_hist.tail(history_tail_months).copy()
    forecast_start = trunc_hist["Date"].iloc[-1]

    plt.figure(figsize=(15, 7))
    plt.plot(
        hist_recent["Date"],
        hist_recent["Value"],
        label=f"Historical Original Data (last {history_tail_months} months)",
        color="#1f77b4",
        linewidth=2.0,
    )

    # Bridge the final observed point to the first forecast point so the
    # history-to-forecast handoff is visually continuous on the chart.
    forecast_plot = forecast[["Date", "Final_Pred_All"]].copy()
    forecast_plot = pd.concat(
        [
            pd.DataFrame(
                {
                    "Date": [trunc_hist["Date"].iloc[-1]],
                    "Final_Pred_All": [trunc_hist["Value"].iloc[-1]],
                }
            ),
            forecast_plot,
        ],
        ignore_index=True,
    )
    plt.plot(
        forecast_plot["Date"],
        forecast_plot["Final_Pred_All"],
        label="Recursive Forecast",
        color="#d62728",
        linewidth=2.4,
    )

    actual_overlap = compare.dropna(subset=["Actual"])
    if not actual_overlap.empty:
        plt.plot(
            actual_overlap["Date"],
            actual_overlap["Actual"],
            label="Actual Available in Forecast Horizon",
            color="#2ca02c",
            linewidth=2.2,
            linestyle="--",
        )

    plt.axvline(
        forecast_start,
        color="black",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label="Forecast Start",
    )
    plt.title("Historical Tail + Recursive Forecast + Actual Overlap")
    plt.xlabel("Date")
    plt.ylabel("Sunspot Number")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=220, bbox_inches="tight")

    if output_compare_csv is not None:
        compare.to_csv(output_compare_csv, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot recursive forecast with actual overlap if available.")
    parser.add_argument("--full-history", default="sunspot_13_month_del.csv")
    parser.add_argument("--truncated-history", required=True)
    parser.add_argument("--forecast-csv", required=True)
    parser.add_argument("--output-png", required=True)
    parser.add_argument("--output-compare-csv", default=None)
    parser.add_argument("--history-tail-months", type=int, default=240)
    args = parser.parse_args()

    build_plot(
        full_history_csv=Path(args.full_history),
        truncated_history_csv=Path(args.truncated_history),
        forecast_csv=Path(args.forecast_csv),
        output_png=Path(args.output_png),
        output_compare_csv=Path(args.output_compare_csv) if args.output_compare_csv else None,
        history_tail_months=args.history_tail_months,
    )


if __name__ == "__main__":
    main()
