"""Figures for the revised manuscript (reads results/summary/summary.json and per-seed files)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys

ROOT = Path(__file__).resolve().parent
RES = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results")   # e.g. results_es
OUT = RES / "figures"
MODELS = ["baseline_lstm", "cnn_lstm", "patchtst"]
LABEL = {"baseline_lstm": "Baseline LSTM", "cnn_lstm": "CNN-LSTM", "patchtst": "PatchTST"}
COLOR = {"baseline_lstm": "#4C72B0", "cnn_lstm": "#DD8452", "patchtst": "#55A868", "persistence": "#7F7F7F"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def load_main():
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "main").glob("main_seed*.json"))]
    return sorted(runs, key=lambda r: r["config"]["seed"])


def fig_main_seedwise(runs, S):
    seeds = [r["config"]["seed"] for r in runs]
    models = [m for m in MODELS if m in runs[0]["models"]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, met, lab in zip(axes, ["mae", "rmse", "r2"], ["MAE (W)", "RMSE (W)", "$R^2$"]):
        for m in models:
            ax.plot(seeds, [r["models"][m]["test"]["pooled_watts"][met] for r in runs], "o-",
                    color=COLOR[m], label=LABEL[m], ms=4)
        ax.axhline(S["persistence"][met], color=COLOR["persistence"], ls="--", lw=1.2, label="Persistence")
        ax.set_xlabel("Seed")
        ax.set_title(lab)
        ax.set_xticks(seeds)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "fig_main_seedwise.png")
    plt.close(fig)


def fig_ablation(S):
    modes = [m for m in ["fft_real", "fft_imag", "fft_both"] if m in S["ablation_significance"]]
    if not modes:
        return
    mets = ["rmse", "mae", "r2"]
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    w = 0.25
    for i, met in enumerate(mets):
        vals = [S["ablation_significance"][m][met]["rel_improvement_pct"] for m in modes]
        bars = ax.bar(np.arange(len(modes)) + (i - 1) * w, vals, w, label={"rmse": "RMSE", "mae": "MAE", "r2": "$R^2$"}[met])
        for b, m in zip(bars, modes):
            p = S["ablation_significance"][m][met]["p_flip"]
            ax.annotate(f"p={p:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom" if b.get_height() >= 0 else "top", fontsize=6.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels(modes)
    ax.set_ylabel("Improvement vs nofft (%)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "fig_ablation.png")
    plt.close(fig)


def fig_household(S):
    users = list(S["household"].keys())
    models = [m for m in MODELS if m in S["household"][users[0]]]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    x = np.arange(len(users))
    w = 0.8 / (len(models) + 1)
    for i, m in enumerate(models):
        mean = [S["household"][u][m]["mae"]["mean"] for u in users]
        std = [S["household"][u][m]["mae"]["std"] for u in users]
        axes[0].bar(x + i * w, mean, w, yerr=std, capsize=2, color=COLOR[m], label=LABEL[m])
    axes[0].bar(x + len(models) * w, [S["household"][u]["persistence"]["mae"] for u in users], w,
                color=COLOR["persistence"], label="Persistence")
    axes[0].set_ylabel("MAE (W)")
    axes[0].legend(frameon=False, fontsize=8, ncol=4)
    rel = [100 * (S["household"][u]["baseline_lstm"]["mae"]["mean"] - S["household"][u]["cnn_lstm"]["mae"]["mean"])
           / S["household"][u]["baseline_lstm"]["mae"]["mean"] for u in users]
    axes[1].bar(x + 0.4 - w / 2, rel, 0.5, color=[COLOR["cnn_lstm"] if r >= 0 else "#C44E52" for r in rel])
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("CNN-LSTM MAE gain\nvs LSTM (%)")
    axes[1].set_xticks(x + 0.4 - w / 2)
    axes[1].set_xticklabels(users)
    fig.savefig(OUT / "fig_household.png")
    plt.close(fig)


def fig_robustness(S):
    models = [m for m in MODELS if m in S["robustness"]["clean"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    fam = {"missing_weather_": ("Missing weather entries (%)", [0, 5, 10, 15, 20]),
           "noise_": (r"Noise $\sigma$ (scaled units)", [0, 0.05, 0.10, 0.15, 0.20])}
    for ax, (prefix, (xl, levels)) in zip(axes, fam.items()):
        keys = ["clean"] + [k for k in S["robustness"] if k.startswith(prefix)]
        for m in models:
            ax.plot(levels[:len(keys)], [S["robustness"][k][m]["mae"]["mean"] for k in keys], "o-",
                    color=COLOR[m], label=LABEL[m], ms=4)
        ax.axhline(S["persistence"]["mae"], color=COLOR["persistence"], ls="--", lw=1.2, label="Persistence (clean)")
        ax.set_xlabel(xl)
    axes[0].set_ylabel("Pooled test MAE (W)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "fig_robustness.png")
    plt.close(fig)


def fig_example(runs, household="H2", hours=24):
    r = runs[0]
    seed = r["config"]["seed"]
    npz = np.load(RES / "main" / f"main_seed{seed}_test_predictions.npz")
    users = r["config"]["users"]
    h_i = users.index(household)
    m = npz["owners"] == h_i
    n = hours * 60
    # Pick the first contiguous day-long stretch of the household's test windows.
    stats = r["split_stats"][household]
    from common import load_all, select_features  # local import keeps module load light
    hh = load_all([household], r["config"]["days"], select_features("fft_both"), r["config"]["seq_length"])[0]
    sc = hh.y_scaler

    def w(v):
        return sc.inverse_transform(v[m][:n].reshape(-1, 1)).reshape(-1)

    t = target_times(household, r["config"]["days"], r["config"]["seq_length"])[:n]
    assert len(t) == n
    # Break the lines where consecutive targets are more than one minute apart (data gaps).
    gap = np.r_[False, np.diff(t.to_numpy()) > np.timedelta64(1, "m")]

    def broken(v):
        tt, vv = list(t), list(v)
        for j in np.flatnonzero(gap)[::-1]:
            tt.insert(j, t[j - 1] + (t[j] - t[j - 1]) / 2)
            vv.insert(j, np.nan)
        return tt, vv

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(*broken(w(npz["y_true"])), color="k", lw=0.8, label="Measured")
    for mod in ["baseline_lstm", "cnn_lstm", "patchtst"]:
        if mod in npz.files:
            ax.plot(*broken(w(npz[mod])), color=COLOR[mod], lw=0.8, alpha=0.85, label=LABEL[mod])
    for j in np.flatnonzero(gap):
        # No targets here: a missing record breaks the run, and a new window needs L + W - 1 minutes of history.
        ax.axvspan(t[j - 1], t[j], color="0.9", lw=0, label="No forecasts" if j == np.flatnonzero(gap)[0] else None)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.set_xlabel(f"Time of the forecast target (household {household}, test partition, seed {seed})")
    ax.set_ylabel("Consumption (W)")
    ax.legend(frameon=False, fontsize=8, ncol=5)
    fig.savefig(OUT / "fig_example.png")
    plt.close(fig)
    print(f"fig_example: targets {t[0]} .. {t[-1]}, gaps at {[str(t[j - 1]) + ' -> ' + str(t[j]) for j in np.flatnonzero(gap)]}")


def target_times(household, days, seq_length):
    """Timestamps of the test-partition forecast targets of one household, in window order.

    Mirrors common.load_all / common.build_household: same truncation, 70/15/15 split,
    run positions with partition breaks, and the validity rule run_pos >= L + W - 1.
    """
    import pandas as pd
    from common import (DATA_PATH, FFT_WINDOW, contiguous_run_position, load_household, load_weather)
    nrows = days * 24 * 60 + 120
    df = load_household(DATA_PATH, household, load_weather(DATA_PATH, nrows), nrows)
    df = df[df["date"] < df["date"].iloc[0] + pd.Timedelta(days=days)].reset_index(drop=True)
    n = len(df)
    train_end, val_end = int(0.70 * n), int(0.85 * n)
    run_pos = contiguous_run_position(df["date"], breaks=np.array([0, train_end, val_end]))
    idx = np.arange(val_end, n)
    idx = idx[run_pos[idx] >= seq_length + FFT_WINDOW - 1]
    return pd.DatetimeIndex(df["date"].iloc[idx].to_numpy())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = json.loads((RES / "summary" / "summary.json").read_text(encoding="utf-8"))
    runs = load_main()
    fig_main_seedwise(runs, S)
    fig_ablation(S)
    fig_household(S)
    fig_robustness(S)
    fig_example(runs)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
