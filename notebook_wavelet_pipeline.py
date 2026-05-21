import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data as Data
from sklearn.preprocessing import MinMaxScaler
from torch.optim.lr_scheduler import StepLR


DEFAULT_CHECKPOINT = "artifacts/notebook_wavelet_pipeline.pt"


@dataclass
class ComponentSpec:
    window_size: int
    output_size: int = 1
    inception_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    bilstm_hidden_sizes: List[int] = field(default_factory=lambda: [128, 256])
    dropout: float = 0.25
    learning_rate: float = 0.001
    batch_size: int = 32


@dataclass
class PipelineConfig:
    data_file: str = "sunspot_13_month_del.csv"
    date_column: str = "Date (13_month)"
    value_column: str = "Monthly mean total sunspot number"
    wavelet_type: str = "db4"
    decomposition_level: int = 3
    split_rate: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    epochs: int = 400
    random_seed: int = 42
    forecast_months: int = 120
    components: Dict[str, ComponentSpec] = field(
        default_factory=lambda: {
            "approx": ComponentSpec(window_size=240, output_size=1),
            "detail3": ComponentSpec(window_size=24),
            "detail2": ComponentSpec(window_size=12),
            "detail1": ComponentSpec(window_size=12),
        }
    )


class InceptionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        branch_channels = out_channels // 4
        self.conv1x1 = nn.Conv1d(in_channels, branch_channels, kernel_size=1, padding=0)
        self.conv3x3 = nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1)
        self.conv5x5 = nn.Conv1d(in_channels, branch_channels, kernel_size=5, padding=2)
        self.pool_conv = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1, padding=0),
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch1 = self.conv1x1(x)
        branch2 = self.conv3x3(x)
        branch3 = self.conv5x5(x)
        branch4 = self.pool_conv(x)
        out = torch.cat([branch1, branch2, branch3, branch4], dim=1)
        out = self.bn(out)
        out = self.relu(out)
        return out


class InceptionCNNBiLSTM_SingleStep(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_size: int,
        window_size: int,
        inception_channels: List[int],
        bilstm_hidden_sizes: List[int],
        dropout: float,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_size = output_size
        self.window_size = window_size
        self.inception_channels = inception_channels
        self.bilstm_hidden_sizes = bilstm_hidden_sizes
        self.dropout = dropout

        self.inception_layers = nn.ModuleList()
        in_channels = input_dim
        for out_channels in inception_channels:
            self.inception_layers.append(InceptionBlock(in_channels, out_channels))
            self.inception_layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
            in_channels = out_channels

        self.bilstm_layers = nn.ModuleList()
        bilstm_input_size = inception_channels[-1]
        for i, hidden_size in enumerate(bilstm_hidden_sizes):
            if i == 0:
                self.bilstm_layers.append(
                    nn.LSTM(
                        bilstm_input_size,
                        hidden_size,
                        batch_first=True,
                        bidirectional=True,
                        dropout=dropout if len(bilstm_hidden_sizes) > 1 else 0,
                    )
                )
            else:
                self.bilstm_layers.append(
                    nn.LSTM(
                        bilstm_hidden_sizes[i - 1] * 2,
                        hidden_size,
                        batch_first=True,
                        bidirectional=True,
                        dropout=0,
                    )
                )

        final_hidden_size = bilstm_hidden_sizes[-1] * 2
        self.fc_layers = nn.Sequential(
            nn.Linear(final_hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        for layer in self.inception_layers:
            x = layer(x)
        x = x.permute(0, 2, 1)
        for bilstm in self.bilstm_layers:
            x, _ = bilstm(x)
        x = x[:, -1, :]
        output = self.fc_layers(x)
        return output.unsqueeze(-1)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def require_pywt():
    try:
        import pywt  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyWavelets is required for this pipeline. Install it with: "
            "python3 -m pip install --user PyWavelets"
        ) from exc
    return pywt


def calculate_statistics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    safe_true = np.where(np.abs(y_true) < 1e-8, 1e-8, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / safe_true)) * 100
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    return {
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2),
        "MAPE": float(mape),
        "Correlation": float(corr),
    }


class WaveletNotebookPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.device = get_device()
        self.models: Dict[str, InceptionCNNBiLSTM_SingleStep] = {}
        self.scalers: Dict[str, MinMaxScaler] = {}
        self.training_history: Dict[str, Dict[str, List[float]]] = {}
        self.original_series: pd.Series | None = None
        self.component_series: Dict[str, np.ndarray] = {}
        self.component_scaled: Dict[str, np.ndarray] = {}
        self.component_dates: pd.DatetimeIndex | None = None

    @staticmethod
    def parse_component_names(component_names: Optional[str]) -> List[str]:
        if component_names is None or component_names.strip().lower() == "all":
            return ["approx", "detail3", "detail2", "detail1"]
        return [name.strip() for name in component_names.split(",") if name.strip()]

    def get_split_lengths(self, series_length: Optional[int] = None) -> Tuple[int, int, int]:
        series_length = series_length if series_length is not None else len(self.original_series or [])
        train_rate, val_rate, _ = self.config.split_rate
        train_len = int(series_length * train_rate)
        val_len = int(series_length * val_rate)
        test_len = series_length - train_len - val_len
        return train_len, val_len, test_len

    def load_series(self, data_file: Optional[str] = None) -> pd.Series:
        data_file = data_file or self.config.data_file
        df = pd.read_csv(data_file)
        df["Date"] = pd.to_datetime(df[self.config.date_column], format="mixed")
        df = df.sort_values("Date").set_index("Date")
        df[self.config.value_column] = pd.to_numeric(df[self.config.value_column], errors="coerce")
        series = df[self.config.value_column].resample("ME").mean().dropna().astype(float)
        return series

    def wavelet_decompose(self, series: np.ndarray) -> Dict[str, np.ndarray]:
        pywt = require_pywt()
        coeffs = pywt.wavedec(
            series,
            self.config.wavelet_type,
            level=self.config.decomposition_level,
        )
        components = {}

        coeffs_approx = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
        components["approx"] = pywt.waverec(coeffs_approx, self.config.wavelet_type)[: len(series)]

        level = len(coeffs) - 1
        detail_map = {1: "detail1", 2: "detail2", 3: "detail3"}
        for i in range(1, len(coeffs)):
            coeffs_detail = [np.zeros_like(coeffs[0])] + [np.zeros_like(c) for c in coeffs[1:]]
            coeffs_detail[i] = coeffs[i]
            detail_level = level - i + 1
            name = detail_map.get(detail_level)
            if name:
                components[name] = pywt.waverec(coeffs_detail, self.config.wavelet_type)[: len(series)]

        missing = {"approx", "detail3", "detail2", "detail1"} - set(components)
        if missing:
            raise RuntimeError(f"Missing decomposed components: {sorted(missing)}")
        return components

    @staticmethod
    def make_data_labels(x_data: np.ndarray, y_label: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(x_data).float(), torch.tensor(y_label).float()

    def data_window_maker_single_step(
        self, time_series: np.ndarray, window_size: int, output_size: int, stride: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        data_x = []
        data_y = []
        data_len = time_series.shape[0]
        for i in range(0, data_len - window_size - output_size + 1, stride):
            data_x.append(time_series[i : i + window_size].reshape(-1, 1))
            data_y.append(time_series[i + window_size : i + window_size + output_size].reshape(-1, 1))
        data_x = np.array(data_x)
        data_y = np.array(data_y)
        return self.make_data_labels(data_x, data_y)

    def make_component_dataset(
        self, scaled_series: np.ndarray, spec: ComponentSpec
    ) -> Dict[str, torch.Tensor]:
        train_rate, val_rate, _ = self.config.split_rate
        num_timesteps = len(scaled_series)
        train_len = int(num_timesteps * train_rate)
        val_len = int(num_timesteps * val_rate)

        trainsets = scaled_series[:train_len]
        valsets = scaled_series[train_len : train_len + val_len]
        testsets = scaled_series[train_len + val_len :]

        train_set, train_label = self.data_window_maker_single_step(
            trainsets, spec.window_size, spec.output_size
        )
        val_set, val_label = self.data_window_maker_single_step(
            valsets, spec.window_size, spec.output_size
        )
        test_set, test_label = self.data_window_maker_single_step(
            testsets, spec.window_size, spec.output_size
        )
        return {
            "train_set": train_set,
            "train_label": train_label,
            "val_set": val_set,
            "val_label": val_label,
            "test_set": test_set,
            "test_label": test_label,
        }

    def make_loaders(self, dataset: Dict[str, torch.Tensor], batch_size: int) -> Dict[str, Data.DataLoader]:
        train_ds = Data.TensorDataset(dataset["train_set"], dataset["train_label"])
        val_ds = Data.TensorDataset(dataset["val_set"], dataset["val_label"])
        test_ds = Data.TensorDataset(dataset["test_set"], dataset["test_label"])
        return {
            "train": Data.DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            "val": Data.DataLoader(val_ds, batch_size=batch_size, shuffle=False),
            "test": Data.DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        }

    def build_model(self, spec: ComponentSpec) -> InceptionCNNBiLSTM_SingleStep:
        return InceptionCNNBiLSTM_SingleStep(
            input_dim=1,
            output_size=spec.output_size,
            window_size=spec.window_size,
            inception_channels=spec.inception_channels,
            bilstm_hidden_sizes=spec.bilstm_hidden_sizes,
            dropout=spec.dropout,
        ).to(self.device)

    def _predict_first_step_scaled(self, model: nn.Module, window: np.ndarray, spec: ComponentSpec) -> float:
        window_tensor = torch.tensor(window.reshape(1, spec.window_size, 1)).float().to(self.device)
        model.eval()
        with torch.no_grad():
            pred_scaled = model(window_tensor).cpu().numpy().reshape(-1)
        return float(pred_scaled[0])

    def train_component(
        self,
        component_name: str,
        model: InceptionCNNBiLSTM_SingleStep,
        loaders: Dict[str, Data.DataLoader],
        learning_rate: float,
    ) -> Tuple[InceptionCNNBiLSTM_SingleStep, Dict[str, List[float]]]:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        loss_function = nn.MSELoss()
        scheduler = StepLR(optimizer, step_size=30, gamma=0.5)
        minimum_val_mse = float("inf")
        best_model_state = None
        train_loss_list: List[float] = []
        val_loss_list: List[float] = []

        print(f"\nTraining component: {component_name}")
        for epoch in range(self.config.epochs):
            model.train()
            train_losses = []
            for seq, labels in loaders["train"]:
                seq, labels = seq.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                y_pred = model(seq)
                loss = loss_function(y_pred, labels)
                train_losses.append(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            train_avg_loss = float(np.mean(train_losses))
            train_loss_list.append(train_avg_loss)

            model.eval()
            val_losses = []
            with torch.no_grad():
                for data, label in loaders["val"]:
                    data, label = data.to(self.device), label.to(self.device)
                    pred = model(data)
                    val_loss = loss_function(pred, label)
                    val_losses.append(val_loss.item())
            val_avg_loss = float(np.mean(val_losses))
            val_loss_list.append(val_avg_loss)
            scheduler.step()

            if (epoch + 1) % 50 == 0 or epoch == 0:
                print(
                    f"  Epoch {epoch+1:4d}/{self.config.epochs} | "
                    f"Train Loss: {train_avg_loss:.8f} | Val Loss: {val_avg_loss:.8f}"
                )

            if val_avg_loss < minimum_val_mse:
                minimum_val_mse = val_avg_loss
                best_model_state = copy.deepcopy(model.state_dict())

        if best_model_state is None:
            raise RuntimeError(f"Failed to train component {component_name}")
        model.load_state_dict(best_model_state)
        history = {"train_loss": train_loss_list, "val_loss": val_loss_list}
        print(f"  Best val loss for {component_name}: {minimum_val_mse:.8f}")
        return model, history

    def fit(
        self,
        data_file: Optional[str] = None,
        train_components: Optional[List[str]] = None,
        reuse_checkpoint: Optional[str] = None,
    ) -> "WaveletNotebookPipeline":
        set_random_seed(self.config.random_seed)
        train_components = train_components or list(self.config.components.keys())
        reuse_pipeline = self.load(reuse_checkpoint) if reuse_checkpoint else None
        self.original_series = self.load_series(data_file)
        self.component_dates = self.original_series.index
        components = self.wavelet_decompose(self.original_series.values)
        self.component_series = components
        self.models = {}
        self.scalers = {}
        self.training_history = {}
        self.component_scaled = {}

        for name, spec in self.config.components.items():
            component_data = components[name]
            if name in train_components:
                scaler = MinMaxScaler()
                scaled = scaler.fit_transform(component_data.reshape(-1, 1)).flatten()
                dataset = self.make_component_dataset(scaled, spec)
                loaders = self.make_loaders(dataset, spec.batch_size)
                model = self.build_model(spec)
                trained_model, history = self.train_component(name, model, loaders, spec.learning_rate)
                self.models[name] = trained_model
                self.scalers[name] = scaler
                self.component_scaled[name] = scaled
                self.training_history[name] = history
            else:
                if reuse_pipeline is None:
                    raise RuntimeError(
                        f"Component '{name}' was excluded from training but no reuse checkpoint was provided."
                    )
                if name not in reuse_pipeline.models or name not in reuse_pipeline.scalers:
                    raise RuntimeError(f"Component '{name}' is missing from reuse checkpoint.")
                self.models[name] = reuse_pipeline.models[name]
                self.scalers[name] = reuse_pipeline.scalers[name]
                self.component_scaled[name] = (
                    self.scalers[name].transform(component_data.reshape(-1, 1)).flatten()
                )
                self.training_history[name] = reuse_pipeline.training_history.get(name, {})

        return self

    def save(self, checkpoint_path: str = DEFAULT_CHECKPOINT) -> None:
        if self.original_series is None:
            raise RuntimeError("Pipeline has not been fitted.")
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "model_states": {name: model.state_dict() for name, model in self.models.items()},
            "scalers": self.scalers,
            "training_history": self.training_history,
            "component_series": self.component_series,
            "component_scaled": self.component_scaled,
            "original_series": self.original_series,
        }
        torch.save(payload, checkpoint_path)
        print(f"Saved pipeline checkpoint to: {checkpoint_path}")

    @classmethod
    def load(cls, checkpoint_path: str = DEFAULT_CHECKPOINT) -> "WaveletNotebookPipeline":
        checkpoint = torch.load(checkpoint_path, map_location=get_device(), weights_only=False)
        config_dict = checkpoint["config"]
        component_specs = {
            name: ComponentSpec(**spec_dict) for name, spec_dict in config_dict["components"].items()
        }
        config_dict["components"] = component_specs
        pipeline = cls(PipelineConfig(**config_dict))
        pipeline.original_series = checkpoint["original_series"]
        pipeline.component_dates = pipeline.original_series.index
        pipeline.component_series = checkpoint["component_series"]
        pipeline.component_scaled = checkpoint["component_scaled"]
        pipeline.scalers = checkpoint["scalers"]
        pipeline.training_history = checkpoint["training_history"]
        pipeline.models = {}
        for name, spec in pipeline.config.components.items():
            model = pipeline.build_model(spec)
            model.load_state_dict(checkpoint["model_states"][name])
            model.eval()
            pipeline.models[name] = model
        return pipeline

    def _recursive_predict_scaled(
        self, model: nn.Module, initial_window: np.ndarray, forecast_steps: int
    ) -> np.ndarray:
        model.eval()
        current_window = torch.tensor(initial_window.reshape(1, -1, 1)).float().to(self.device)
        predictions = []
        with torch.no_grad():
            while len(predictions) < forecast_steps:
                pred = model(current_window)
                pred_values = pred[0, :, 0].cpu().numpy().tolist()
                remaining = forecast_steps - len(predictions)
                take = pred_values[:remaining]
                predictions.extend(take)
                append_tensor = pred[:, : len(take), :]
                current_window = torch.cat([current_window[:, len(take) :, :], append_tensor], dim=1)
        return np.array(predictions).reshape(-1, 1)

    def recursive_forecast(self, months: Optional[int] = None, data_file: Optional[str] = None) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("Pipeline has no loaded models.")
        months = months or self.config.forecast_months
        target_series = self.load_series(data_file) if data_file else self.original_series
        if target_series is None:
            raise RuntimeError("No source series available.")

        components = self.wavelet_decompose(target_series.values)
        future_parts = {}
        for name, spec in self.config.components.items():
            scaled = self.scalers[name].transform(components[name].reshape(-1, 1)).flatten()
            initial_window = scaled[-spec.window_size :]
            pred_scaled = self._recursive_predict_scaled(self.models[name], initial_window, months)
            pred = self.scalers[name].inverse_transform(pred_scaled).flatten()
            future_parts[name] = pred

        future_dates = pd.date_range(
            start=target_series.index[-1] + pd.DateOffset(months=1),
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

    def _predict_components_at_indices(self, indices: np.ndarray) -> pd.DataFrame:
        if self.original_series is None:
            raise RuntimeError("No source series loaded.")

        dates = self.original_series.index
        rows = []
        for t in indices:
            preds = {}
            for name, spec in self.config.components.items():
                scaled = self.component_scaled[name]
                window = scaled[t - spec.window_size : t]
                pred_scaled_first = self._predict_first_step_scaled(self.models[name], window, spec)
                pred = self.scalers[name].inverse_transform(np.array([[pred_scaled_first]])).flatten()[0]
                preds[name] = pred

            final_pred_3 = preds["approx"] + preds["detail3"] + preds["detail2"]
            final_pred_all = final_pred_3 + preds["detail1"]
            rows.append(
                {
                    "Date": dates[t],
                    "Original": float(self.original_series.iloc[t]),
                    "Approx_Pred": preds["approx"],
                    "Detail3_Pred": preds["detail3"],
                    "Detail2_Pred": preds["detail2"],
                    "Detail1_Pred": preds["detail1"],
                    "Final_Pred_3": final_pred_3,
                    "Final_Pred_All": final_pred_all,
                }
            )
        return pd.DataFrame(rows)

    def one_step_predictions(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        if self.original_series is None:
            raise RuntimeError("No source series loaded.")
        data_len = len(self.original_series)
        max_window = max(spec.window_size for spec in self.config.components.values())
        dates = self.original_series.index

        indices = np.arange(max_window, data_len)
        if start_date is not None:
            start_ts = pd.Timestamp(start_date)
            indices = indices[dates[indices] >= start_ts]
        if end_date is not None:
            end_ts = pd.Timestamp(end_date)
            indices = indices[dates[indices] <= end_ts]
        return self._predict_components_at_indices(indices)

    def validation_predictions(self) -> pd.DataFrame:
        if self.original_series is None:
            raise RuntimeError("No source series loaded.")

        approx_spec = self.config.components["approx"]
        train_len, val_len, _ = self.get_split_lengths(len(self.original_series))
        n_val_samples = val_len - approx_spec.window_size
        if n_val_samples <= 0:
            raise RuntimeError(
                "Validation split is too short for the notebook-exact validation window. "
                f"Need more than {approx_spec.window_size} points in validation."
            )

        val_target_start = train_len + approx_spec.window_size
        val_target_indices = np.arange(val_target_start, val_target_start + n_val_samples)
        return self._predict_components_at_indices(val_target_indices)

    def evaluate_range(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict[str, float]:
        df = self.one_step_predictions(start_date=start_date, end_date=end_date)
        return calculate_statistics(df["Original"].values, df["Final_Pred_All"].values)


def cli_train(args: argparse.Namespace) -> None:
    config = PipelineConfig(
        data_file=args.data_file,
        epochs=args.epochs,
        forecast_months=args.forecast_months,
    )
    pipeline = WaveletNotebookPipeline(config)
    train_components = WaveletNotebookPipeline.parse_component_names(args.train_components)
    pipeline.fit(
        data_file=args.data_file,
        train_components=train_components,
        reuse_checkpoint=args.reuse_checkpoint,
    )
    pipeline.save(args.checkpoint)


def cli_forecast(args: argparse.Namespace) -> None:
    pipeline = WaveletNotebookPipeline.load(args.checkpoint)
    forecast_df = pipeline.recursive_forecast(months=args.months, data_file=args.data_file)
    output = args.output or f"all_four_components_{args.months}_months_forecast.csv"
    forecast_df.to_csv(output, index=False, encoding="utf-8-sig")
    print(forecast_df.head())
    print(f"Saved forecast to: {output}")


def cli_validate(args: argparse.Namespace) -> None:
    pipeline = WaveletNotebookPipeline.load(args.checkpoint)
    if args.mode == "validation":
        pred_df = pipeline.validation_predictions()
        output = args.output or "validation_predictions.csv"
    else:
        pred_df = pipeline.one_step_predictions(start_date=args.start_date, end_date=args.end_date)
        output = args.output or "history_predictions.csv"
    pred_df.to_csv(output, index=False, encoding="utf-8-sig")
    metrics = calculate_statistics(pred_df["Original"].values, pred_df["Final_Pred_All"].values)
    metrics_output = args.metrics_output
    if metrics_output is None:
        output_path = Path(output)
        metrics_output = str(output_path.with_name(f"{output_path.stem}_metrics.json"))
    Path(metrics_output).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved predictions to: {output}")
    print(f"Saved metrics to: {metrics_output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Notebook-exact wavelet + InceptionCNN-BiLSTM pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--data-file", default="sunspot_13_month_del.csv")
    train_parser.add_argument("--epochs", type=int, default=400)
    train_parser.add_argument("--forecast-months", type=int, default=120)
    train_parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    train_parser.add_argument("--train-components", default="all")
    train_parser.add_argument("--reuse-checkpoint", default=None)
    train_parser.set_defaults(func=cli_train)

    forecast_parser = subparsers.add_parser("forecast")
    forecast_parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    forecast_parser.add_argument("--data-file", default=None)
    forecast_parser.add_argument("--months", type=int, default=120)
    forecast_parser.add_argument("--output", default=None)
    forecast_parser.set_defaults(func=cli_forecast)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    validate_parser.add_argument("--mode", choices=["validation", "history"], default="validation")
    validate_parser.add_argument("--start-date", default=None)
    validate_parser.add_argument("--end-date", default=None)
    validate_parser.add_argument("--output", default=None)
    validate_parser.add_argument("--metrics-output", default=None)
    validate_parser.set_defaults(func=cli_validate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
