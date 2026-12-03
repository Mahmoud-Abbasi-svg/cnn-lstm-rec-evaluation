"""Test error split by how much consumption changes in the forecast minute.

Persistence predicts c_{t-1}, so its absolute error equals |c_t - c_{t-1}| exactly.
Splitting the test minutes by that step size shows where the learned models gain
or lose against persistence. Reads <results>/main/*_test_predictions.npz and
writes <results>/summary/error_regimes.json and tables/table_h_error_regimes.tex.

usage: python error_regimes.py results_es
"""

import json
import sys
from pathlib import Path

import numpy as np

from aggregate import best_set, bold
from common import TARGET, load_all

ROOT = Path(__file__).resolve().parent
RES = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results_es")
MODELS = ["baseline_lstm", "cnn_lstm", "patchtst"]
LABEL = {"baseline_lstm": "Baseline LSTM", "cnn_lstm": "CNN-LSTM", "patchtst": "PatchTST"}
EDGES = [0.0, 10.0, 100.0, 500.0, np.inf]
NAMES = ["$<$10 W", "10--100 W", "100--500 W", "$\\geq$500 W"]


def to_watts(hh, owners, v):
    out = np.empty(v.shape, dtype=np.float64)
    for i, h in enumerate(hh):
        m = owners == i
        out[m] = h.y_scaler.inverse_transform(v[m].reshape(-1, 1)).reshape(-1)
    return out


def main():
    runs = sorted((json.loads(p.read_text(encoding="utf-8")) for p in (RES / "main").glob("main_seed*.json")),
                  key=lambda r: r["config"]["seed"])
    cfg = runs[0]["config"]
    # Only the target is needed here; window validity does not depend on the feature set.
    hh = load_all(cfg["users"], cfg["days"], [TARGET], cfg["seq_length"])
    owners = np.concatenate([np.full(len(h.y["test"]), i) for i, h in enumerate(hh)])
    y_true = to_watts(hh, owners, np.concatenate([h.y["test"].reshape(-1) for h in hh]))
    y_prev = to_watts(hh, owners, np.concatenate([h.y_last["test"] for h in hh]))
    step = np.abs(y_true - y_prev)
    bins = np.digitize(step, EDGES[1:-1])

    per_seed = {m: [] for m in MODELS}
    for r in runs:
        z = np.load(RES / "main" / f"main_seed{r['config']['seed']}_test_predictions.npz")
        assert np.array_equal(z["owners"], owners), "window order differs from the saved predictions"
        assert np.allclose(to_watts(hh, owners, z["y_true"]), y_true, atol=1e-3), "targets differ"
        for m in MODELS:
            err = np.abs(to_watts(hh, owners, z[m]) - y_true)
            per_seed[m].append([err[bins == b].mean() for b in range(len(NAMES))] + [err.mean()])

    out = {"edges_w": [e if np.isfinite(e) else None for e in EDGES], "n_test": int(len(step)), "bins": []}
    for b, name in enumerate(NAMES):
        sel = bins == b
        row = {"name": name, "share_pct": float(100 * sel.mean()),
               "share_of_persistence_abs_error_pct": float(100 * step[sel].sum() / step.sum()),
               "persistence_mae": float(step[sel].mean())}
        for m in MODELS:
            v = np.array(per_seed[m])[:, b]
            row[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
        out["bins"].append(row)
    out["overall"] = {"persistence_mae": float(step.mean()),
                      **{m: float(np.array(per_seed[m])[:, -1].mean()) for m in MODELS}}
    (RES / "summary" / "error_regimes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    rows = []
    for row in out["bins"]:
        b = best_set([row["persistence_mae"]] + [row[m]["mean"] for m in MODELS], 1)
        pers_cell = bold(f"{row['persistence_mae']:.1f}", 0 in b)
        rows.append(f"{row['name']} & {row['share_pct']:.1f} & {row['share_of_persistence_abs_error_pct']:.1f} & "
                    f"{pers_cell} & "
                    + " & ".join(bold(f"{row[m]['mean']:.1f} $\\pm$ {row[m]['std']:.1f}", i + 1 in b)
                                 for i, m in enumerate(MODELS)) + " \\\\")
    o = out["overall"]
    b = best_set([o["persistence_mae"]] + [o[m] for m in MODELS], 1)
    rows.append("\\midrule")
    pers_cell = bold(f"{o['persistence_mae']:.1f}", 0 in b)
    rows.append(f"All test minutes & 100.0 & 100.0 & {pers_cell} & "
                + " & ".join(bold(f"{o[m]:.1f}", i + 1 in b) for i, m in enumerate(MODELS)) + " \\\\")
    tex = ("\\begin{table}[!htbp]\n\\centering\n"
           f"\\caption{{Test MAE (W) by the size of the one-minute consumption step $|c_t - c_{{t-1}}|$, pooled over "
           f"households ({len(runs)} seeds, mean $\\pm$ std). Persistence's absolute error equals the step size, so "
           "its MAE in each band is the mean step. ``Share'' is the fraction of test minutes in the band; "
           "``Pers. error share'' is the band's fraction of persistence's total absolute error. Bold marks the "
           "lowest MAE in each row; it does not indicate statistical significance.}\n"
           "\\label{tab:error_regimes}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lrrrccc}\n\\toprule\n"
           "Step size & Share (\\%) & Pers. error share (\\%) & Persistence & "
           + " & ".join(LABEL[m] for m in MODELS) + " \\\\\n\\midrule\n" + "\n".join(rows)
           + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    (RES / "summary" / "tables").mkdir(parents=True, exist_ok=True)
    (RES / "summary" / "tables" / "table_h_error_regimes.tex").write_text(tex, encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
