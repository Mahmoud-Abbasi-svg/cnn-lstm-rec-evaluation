"""Shared pipeline for the revised (R1) experiments.

Changes relative to chronological_split_implementation/ (the submitted version):
  1. Timestamps are parsed with explicit formats. Household files use
     month/day/year, weather.csv uses day/month/year. The submitted code let
     pandas infer the format, so the merge silently kept only 1 Jan 2020.
  2. FFT features are causal: at each minute t they are computed from the
     trailing W consumption values ending at t (never from later values).
     Only a few low-frequency bins are kept, so each channel is a genuine
     time-indexed signal aligned with the input window.
  3. Rows with missing power records are removed and treated as gaps.
     Partition boundaries (train/val/test) are also treated as gaps. No input
     window, and no FFT history, ever crosses a gap.
  4. Every model is re-seeded immediately before construction, so the same
     seed gives identical weights and batch order regardless of which other
     models were trained in the same process.
  5. Metrics are reported both on the scaled target and in watts.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler

import os

# StoreNet CSV files (H1_W.csv ... H10_W.csv, weather.csv); override with the DCAI_DATA environment variable.
DATA_PATH = Path(os.environ.get("DCAI_DATA", Path(__file__).resolve().parent / "data"))

POWER_FEATURES = ["production_w", "charge_w", "discharge_w"]
WEATHER_FEATURES = ["speed", "dir", "drybulb", "soltot"]
RAW_FEATURES = POWER_FEATURES + WEATHER_FEATURES
TARGET = "consumption_w"

POWER_DATE_FORMAT = "%m/%d/%Y %H:%M"
WEATHER_DATE_FORMAT = "%d/%m/%Y %H:%M"

# Causal rolling FFT configuration.
FFT_WINDOW = 60          # trailing window W (minutes)
FFT_BINS = (0, 1, 2, 3)  # k=0 (window sum) and periods 60, 30, 20 min


def fft_real_names():
    return [f"fft_re_k{k}" for k in FFT_BINS]


def fft_imag_names():
    # Im(X(0)) is identically zero for a real signal, so it is skipped.
    return [f"fft_im_k{k}" for k in FFT_BINS if k != 0]


def select_features(mode: str) -> list[str]:
    """Input channels. Past consumption (rows t-L .. t-1) is always included; the
    target is consumption at t, which never appears inside its own input window."""
    base = RAW_FEATURES + [TARGET]
    if mode == "nofft":
        return base
    if mode == "fft_real":
        return base + fft_real_names()
    if mode == "fft_imag":
        return base + fft_imag_names()
    if mode == "fft_both":
        return base + fft_real_names() + fft_imag_names()
    raise ValueError(f"Unknown feature mode: {mode}")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_weather(data_path: Path, nrows: int) -> pd.DataFrame:
    w = pd.read_csv(data_path / "weather.csv", nrows=nrows, low_memory=False)
    w.columns = w.columns.str.strip().str.lower()
    w["date"] = pd.to_datetime(w["date"], format=WEATHER_DATE_FORMAT)
    return w[["date"] + WEATHER_FEATURES]


def load_household(data_path: Path, user: str, weather: pd.DataFrame, nrows: int) -> pd.DataFrame:
    p = pd.read_csv(data_path / f"{user}_W.csv", nrows=nrows)
    p.columns = p.columns.str.strip().str.lower()
    p["date"] = pd.to_datetime(p["date"], format=POWER_DATE_FORMAT)
    p = p[["date"] + POWER_FEATURES + [TARGET]]
    df = p.merge(weather, on="date", how="inner").sort_values("date").reset_index(drop=True)
    for c in RAW_FEATURES + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Missing power records are dropped; the resulting time gaps break windows.
    df = df.dropna(subset=RAW_FEATURES + [TARGET]).reset_index(drop=True)
    return df


def contiguous_run_position(dates: pd.Series, breaks: np.ndarray | None = None) -> np.ndarray:
    """Position of each row inside its contiguous 1-minute run (0 at run start).

    A new run starts after a missing minute or at any index listed in `breaks`.
    """
    gap = dates.diff().ne(pd.Timedelta(minutes=1)).to_numpy().copy()
    if breaks is not None:
        gap[breaks] = True
    run_id = np.cumsum(gap)
    pos = np.zeros(len(dates), dtype=np.int64)
    # position = index - first index of the run
    first_idx = pd.Series(np.arange(len(dates))).groupby(run_id).transform("min").to_numpy()
    pos[:] = np.arange(len(dates)) - first_idx
    return pos


def add_causal_fft(df: pd.DataFrame, run_pos: np.ndarray) -> pd.DataFrame:
    """Append trailing-window FFT channels computed from consumption only.

    For row t the window is consumption[t-W+1 .. t]; rows whose trailing
    window would cross a gap get NaN (they are never used as inputs).
    """
    x = df[TARGET].to_numpy(dtype=np.float64)
    W = FFT_WINDOW
    n = len(x)
    re = np.full((n, len(FFT_BINS)), np.nan)
    im = np.full((n, len(FFT_BINS)), np.nan)
    if n >= W:
        windows = sliding_window_view(x, W)              # windows[j] = x[j .. j+W-1]
        spec = np.fft.rfft(windows, axis=1)[:, list(FFT_BINS)]
        end_idx = np.arange(W - 1, n)                     # window ending at t
        valid = run_pos[end_idx] >= W - 1                 # whole window inside one run
        re[end_idx[valid]] = spec[valid].real
        im[end_idx[valid]] = spec[valid].imag
    for j, k in enumerate(FFT_BINS):
        df[f"fft_re_k{k}"] = re[:, j]
        if k != 0:
            df[f"fft_im_k{k}"] = im[:, j]
    return df


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

@dataclass
class HouseholdData:
    user: str
    x: dict            # split -> (n, L, d) float32
    y: dict            # split -> (n, 1) float32, scaled
    y_last: dict       # split -> (n,) scaled consumption at t-1 (persistence)
    y_scaler: MinMaxScaler
    x_median_scaled: np.ndarray
    stats: dict = field(default_factory=dict)


def build_household(df: pd.DataFrame, user: str, features: list[str], seq_length: int,
                    split=(0.70, 0.85)) -> HouseholdData:
    n = len(df)
    train_end = int(split[0] * n)
    val_end = int(split[1] * n)

    # Partition boundaries act as gaps: nothing (window or FFT history) crosses them.
    run_pos = contiguous_run_position(df["date"], breaks=np.array([0, train_end, val_end]))
    df = add_causal_fft(df.copy(), run_pos)

    x_scaler = MinMaxScaler().fit(df.loc[: train_end - 1, features].dropna().to_numpy())
    y_scaler = MinMaxScaler().fit(df.loc[: train_end - 1, [TARGET]].to_numpy())

    x_all = x_scaler.transform(df[features].to_numpy())
    y_all = y_scaler.transform(df[[TARGET]].to_numpy()).reshape(-1)
    x_median_scaled = np.nanmedian(x_all[:train_end], axis=0)

    # Target index i is valid when rows i-L-W+1 .. i all lie in one run:
    # the L input rows (i-L .. i-1) each need a full FFT history of W rows.
    need = seq_length + FFT_WINDOW - 1
    bounds = {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, n)}
    xs, ys, ylast, stats = {}, {}, {}, {"rows": n, "start": str(df["date"].iloc[0]),
                                          "end": str(df["date"].iloc[-1])}
    for name, (a, b) in bounds.items():
        idx = np.arange(a, b)
        idx = idx[run_pos[idx] >= need]
        win = sliding_window_view(x_all, seq_length, axis=0)  # win[j] = x_all[j .. j+L-1] as (d, L)
        xw = win[idx - seq_length].transpose(0, 2, 1)
        assert not np.isnan(xw).any(), f"NaN in {user} {name} windows"
        xs[name] = xw.astype(np.float32)
        ys[name] = y_all[idx].reshape(-1, 1).astype(np.float32)
        ylast[name] = y_all[idx - 1].astype(np.float32)
        stats[f"{name}_rows"] = int(b - a)
        stats[f"{name}_windows"] = int(len(idx))
        stats[f"{name}_period"] = [str(df["date"].iloc[a]), str(df["date"].iloc[b - 1])]
    stats["dropped_missing_minutes"] = int(
        (df["date"].iloc[-1] - df["date"].iloc[0]) / pd.Timedelta(minutes=1) + 1 - n)
    return HouseholdData(user, xs, ys, ylast, y_scaler, x_median_scaled, stats)


def load_all(users: list[str], days: int, features: list[str], seq_length: int,
             data_path: Path = DATA_PATH) -> list[HouseholdData]:
    nrows = days * 24 * 60 + 120  # small margin for the 1 h offset between files
    weather = load_weather(data_path, nrows)
    out = []
    for u in users:
        df = load_household(data_path, u, weather, nrows)
        df = df[df["date"] < df["date"].iloc[0] + pd.Timedelta(days=days)].reset_index(drop=True)
        out.append(build_household(df, u, features, seq_length))
    return out


def stack(hh: list[HouseholdData], split: str, stride: int = 1):
    xs, ys, owners = [], [], []
    for h_i, h in enumerate(hh):
        x, y = h.x[split][::stride], h.y[split][::stride]
        xs.append(x)
        ys.append(y)
        owners.append(np.full(len(y), h_i))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(owners)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class BaselineLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))


class CNNLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=3, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(32, hidden_dim, num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = torch.relu(self.conv1(x))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))


class PatchTSTRegressor(nn.Module):
    """Compact PatchTST-style encoder (Nie et al., ICLR 2023) for one-step regression.

    Channel-independent patching with a shared Transformer encoder, as in
    PatchTST. The task is a single target (next-minute consumption) predicted
    from all input channels, past consumption included, so instead of PatchTST's
    per-channel forecasting head the patch representations of all channels are
    flattened and mapped to the scalar forecast by one linear head.
    """

    def __init__(self, input_dim, seq_length=60, patch_len=12, stride=6, d_model=64,
                 n_heads=4, n_layers=2, d_ff=128, dropout=0.2):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (seq_length - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(input_dim * self.n_patches * d_model, 1)

    def forward(self, x):                                # x: (B, L, C)
        b, _, c = x.shape
        x = x.permute(0, 2, 1)                           # (B, C, L)
        patches = x.unfold(-1, self.patch_len, self.stride)  # (B, C, P, patch_len)
        z = self.embed(patches.reshape(b * c, self.n_patches, self.patch_len)) + self.pos
        z = self.encoder(z)                              # (B*C, P, D)
        z = z.reshape(b, -1)
        return self.head(self.dropout(z))


MODEL_REGISTRY = {
    "baseline_lstm": lambda d, L: BaselineLSTM(d),
    "cnn_lstm": lambda d, L: CNNLSTM(d),
    "patchtst": lambda d, L: PatchTSTRegressor(d, seq_length=L),
}


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        return torch.device("cuda")
    return torch.device("cpu")


GRAD_CLIP_NORM = 1.0
# PatchTST uses the learning rate recommended by its authors (Nie et al., 2023);
# with 1e-3 its training diverged in pilot runs. Recurrent models use 1e-3.
MODEL_LR = {"baseline_lstm": 1e-3, "cnn_lstm": 1e-3, "patchtst": 1e-4}


def train_model(model, x_tr, y_tr, x_va, y_va, epochs, batch_size, lr, seed, device, log=print,
                patience=None):
    """Adam + MSE with gradient-norm clipping; keeps the lowest-validation-MSE checkpoint.

    With `patience`, training stops early once the validation MSE has not improved
    for `patience` consecutive epochs (at most `epochs` epochs in total)."""
    model.to(device)
    g = torch.Generator().manual_seed(seed)
    x_tr_t, y_tr_t = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    if device.type == "cuda":
        try:  # pinned host memory speeds up transfers but is optional
            x_tr_t, y_tr_t = x_tr_t.pin_memory(), y_tr_t.pin_memory()
        except RuntimeError:
            torch.cuda.empty_cache()
    crit = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, best_epoch, history = float("inf"), None, 0, []
    t0 = time.perf_counter()
    n = len(x_tr_t)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        tl, nb = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = x_tr_t[idx].to(device, non_blocking=True)
            yb = y_tr_t[idx].to(device, non_blocking=True)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            opt.step()
            tl += loss.item()
            nb += 1
        val_pred = predict(model, x_va, device, batch_size * 8)
        vl = float(np.mean((val_pred - y_va.reshape(-1)) ** 2))
        history.append({"epoch": epoch, "train_loss": tl / max(nb, 1), "val_loss": vl})
        log(f"  epoch {epoch:02d}/{epochs} train={tl / max(nb, 1):.6f} val={vl:.6f} "
            f"({time.perf_counter() - t0:.0f}s)")
        if vl < best_val:
            best_val, best_epoch = vl, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if patience is not None and epoch - best_epoch >= patience:
            log(f"  early stop at epoch {epoch} (best {best_epoch})")
            break
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val_mse": best_val, "epochs_run": len(history),
            "patience": patience, "history": history, "train_seconds": time.perf_counter() - t0}


@torch.no_grad()
def predict(model, x, device, batch_size=2048) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[i:i + batch_size]).to(device)
        out.append(model(xb).float().cpu().numpy().reshape(-1))
    return np.concatenate(out) if out else np.empty(0)


def smape(a, p):
    return float(100.0 * np.mean(2.0 * np.abs(p - a) / (np.abs(a) + np.abs(p) + 1e-8)))


def metric_block(true, pred) -> dict:
    err = pred - true
    sst = float(np.sum((true - true.mean()) ** 2))
    return {
        "mse": float(np.mean(err ** 2)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else float("nan"),
        "smape": smape(true, pred),
    }


def evaluate(pred_scaled: np.ndarray, hh: list[HouseholdData], split: str, owners: np.ndarray) -> dict:
    """Pooled + per-household metrics, on the scaled target and in watts."""
    true_scaled = np.concatenate([h.y[split].reshape(-1) for h in hh])
    true_w = np.empty_like(true_scaled, dtype=np.float64)
    pred_w = np.empty_like(pred_scaled, dtype=np.float64)
    for h_i, h in enumerate(hh):
        m = owners == h_i
        true_w[m] = h.y_scaler.inverse_transform(true_scaled[m].reshape(-1, 1)).reshape(-1)
        pred_w[m] = h.y_scaler.inverse_transform(pred_scaled[m].reshape(-1, 1)).reshape(-1)
    res = {"pooled_scaled": metric_block(true_scaled, pred_scaled),
           "pooled_watts": metric_block(true_w, pred_w),
           "per_household_scaled": {}, "per_household_watts": {}}
    for h_i, h in enumerate(hh):
        m = owners == h_i
        res["per_household_scaled"][h.user] = metric_block(true_scaled[m], pred_scaled[m])
        res["per_household_watts"][h.user] = metric_block(true_w[m], pred_w[m])
    return res


# ---------------------------------------------------------------------------
# Robustness perturbations (applied to the scaled test inputs only)
# ---------------------------------------------------------------------------

MISSING_RATES = (0.05, 0.10, 0.15, 0.20)
NOISE_SIGMAS = (0.05, 0.10, 0.15, 0.20)


def perturb_missing_weather(x, features, row_medians, rate, rng):
    """Each weather entry (per window, per time step) is independently replaced,
    with probability `rate`, by that feature's training-set median in scaled units
    (median of the window's own household). `row_medians` has shape (n, d)."""
    out = x.copy()
    for f in WEATHER_FEATURES:
        j = features.index(f)
        mask = rng.random(out.shape[:2]) < rate
        out[:, :, j] = np.where(mask, row_medians[:, j:j + 1], out[:, :, j])
    return out


def perturb_sensor_noise(x, features, sigma, rng):
    """Additive zero-mean Gaussian noise with std `sigma` in scaled (0-1 train range)
    units on the seven exogenous measured inputs (production, charge, discharge and
    the four weather variables), independently per window and time step. The
    household's own consumption history and its FFT channels are left unperturbed.
    No clipping."""
    out = x.copy()
    for f in RAW_FEATURES:
        j = features.index(f)
        out[:, :, j] += rng.normal(0.0, sigma, size=out.shape[:2]).astype(np.float32)
    return out


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
