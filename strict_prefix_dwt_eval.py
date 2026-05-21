import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from notebook_wavelet_pipeline import WaveletNotebookPipeline, calculate_statistics


def target_indices_for_mode(pipeline: WaveletNotebookPipeline, mode: str) -> np.ndarray:
    if pipeline.original_series is None:
        raise RuntimeError("Checkpoint has no original series.")

    data_len = len(pipeline.original_series)
    train_len, val_len, _ = pipeline.get_split_lengths(data_len)
    max_window = max(spec.window_size for spec in pipeline.config.components.values())

    if mode == "validation":
        start = train_len + max_window
        end = train_len + val_len
    elif mode == "test":
        start = train_len + val_len
        end = data_len
    elif mode == "all":
        start = max_window
        end = data_len
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return np.arange(start, end)


def strict_prefix_one_step_predictions(
    pipeline: WaveletNotebookPipeline,
    mode: str,
    progress_every: int = 50,
) -> pd.DataFrame:
    if pipeline.original_series is None:
        raise RuntimeError("Checkpoint has no original series.")

    series = pipeline.original_series
    dates = series.index
    indices = target_indices_for_mode(pipeline, mode)
    rows = []

    for n, t in enumerate(indices, start=1):
        prefix = series.iloc[:t].values.astype(float)
        components = pipeline.wavelet_decompose(prefix)
        preds = {}

        for name, spec in pipeline.config.components.items():
            component_prefix = components[name]
            scaled = pipeline.scalers[name].transform(component_prefix.reshape(-1, 1)).flatten()
            window = scaled[-spec.window_size :]
            pred_scaled_first = pipeline._predict_first_step_scaled(pipeline.models[name], window, spec)
            pred = pipeline.scalers[name].inverse_transform(np.array([[pred_scaled_first]])).flatten()[0]
            preds[name] = float(pred)

        final_pred_3 = preds["approx"] + preds["detail3"] + preds["detail2"]
        final_pred_all = final_pred_3 + preds["detail1"]
        rows.append(
            {
                "Date": dates[t],
                "Original": float(series.iloc[t]),
                "Approx_Pred": preds["approx"],
                "Detail3_Pred": preds["detail3"],
                "Detail2_Pred": preds["detail2"],
                "Detail1_Pred": preds["detail1"],
                "Final_Pred_3": final_pred_3,
                "Final_Pred_All": final_pred_all,
            }
        )

        if progress_every and (n % progress_every == 0 or n == len(indices)):
            print(f"Processed {n}/{len(indices)} targets for mode={mode}")

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict prefix-only DWT one-step evaluation.")
    parser.add_argument("--checkpoint", default="artifacts/notebook_wavelet_pipeline_400ep.pt")
    parser.add_argument("--mode", choices=["validation", "test", "all"], default="validation")
    parser.add_argument("--output", default=None)
    parser.add_argument("--metrics-output", default=None)
    parser.add_argument("--progress-every", type=int, default=50)
    args = parser.parse_args()

    pipeline = WaveletNotebookPipeline.load(args.checkpoint)
    pred_df = strict_prefix_one_step_predictions(
        pipeline=pipeline,
        mode=args.mode,
        progress_every=args.progress_every,
    )
    metrics = calculate_statistics(pred_df["Original"].values, pred_df["Final_Pred_All"].values)

    output = args.output or f"artifacts/strict_prefix_dwt_{args.mode}_predictions.csv"
    metrics_output = args.metrics_output or f"artifacts/strict_prefix_dwt_{args.mode}_metrics.json"
    pred_df.to_csv(output, index=False, encoding="utf-8-sig")

    payload = {
        "checkpoint": args.checkpoint,
        "mode": args.mode,
        "count": int(len(pred_df)),
        "metrics": metrics,
    }
    Path(metrics_output).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    print(f"Saved predictions to: {output}")
    print(f"Saved metrics to: {metrics_output}")


if __name__ == "__main__":
    main()
