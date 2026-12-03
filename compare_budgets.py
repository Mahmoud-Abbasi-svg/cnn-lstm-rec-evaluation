"""Fixed 10-epoch budget (results/) vs early stopping (results_es/).

Writes results_es/summary/tables/table_g_training_budget.tex and
results_es/summary/training_budget.json.
"""

import json
from pathlib import Path

import numpy as np

from aggregate import ND, best_set, bold, pm, sgn

ROOT = Path(__file__).resolve().parent
MODELS = ["baseline_lstm", "cnn_lstm", "patchtst"]
LABEL = {"baseline_lstm": "Baseline LSTM", "cnn_lstm": "CNN-LSTM", "patchtst": "PatchTST"}
BUDGETS = {"fixed10": ("results", "Fixed, 10 epochs"), "early_stop": ("results_es", "Early stopping ($\\leq$50, patience 5)")}


def main():
    S = {k: json.loads((ROOT / d / "summary" / "summary.json").read_text(encoding="utf-8"))
         for k, (d, _) in BUDGETS.items()}
    out = {}
    rows = []
    p = S["early_stop"]["persistence"]          # deterministic, identical in both campaigns
    k_p = len(MODELS)                           # index of persistence in the comparison
    pers_best = {met: False for met in ("rmse", "mae", "r2")}
    for k, (_, name) in BUDGETS.items():
        s = S[k]
        out[k] = {"main": s["main"], "cnn_vs_lstm": s["significance"]["cnn_lstm_vs_baseline_lstm"],
                  "best_epoch_median": {m: float(np.median(s["best_epoch"][m])) for m in MODELS},
                  "train_seconds": s["train_seconds"]}
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{name}}}}} \\\\")
        # Within each budget, the three models are compared together with the persistence reference.
        best = {met: best_set([s["main"][m][met]["mean"] for m in MODELS] + [p[met]], ND[met], higher=(met == "r2"))
                for met in ("rmse", "mae", "r2")}
        for met in pers_best:
            pers_best[met] |= k_p in best[met]
        for i, m in enumerate(MODELS):
            d = s["main"][m]
            r2_cell = bold(f"{d['r2']['mean']:.3f}", i in best["r2"])
            rows.append(f"{LABEL[m]} & {bold(pm(d['rmse']), i in best['rmse'])} & "
                        f"{bold(pm(d['mae']), i in best['mae'])} & {r2_cell} & "
                        f"{np.median(s['best_epoch'][m]):g} & {s['train_seconds'][m]['mean']:.0f} \\\\")
        c = s["significance"]["cnn_lstm_vs_baseline_lstm"]
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\quad CNN-LSTM vs LSTM: RMSE {sgn(c['rmse']['rel_improvement_pct'])}\\% "
                    f"($p_{{\\text{{flip}}}}$={c['rmse']['p_flip']:.3f}, W/L {c['rmse']['wins']}/{c['rmse']['losses']}); "
                    f"MAE {sgn(c['mae']['rel_improvement_pct'])}\\% ($p_{{\\text{{flip}}}}$={c['mae']['p_flip']:.3f}, "
                    f"W/L {c['mae']['wins']}/{c['mae']['losses']})}} \\\\")
        rows.append("\\midrule")
    rows.pop()
    pc = {met: bold(f"{p[met]:.{ND[met]}f}", pers_best[met]) for met in ("rmse", "mae", "r2")}
    rows += ["\\midrule", f"Persistence & {pc['rmse']} & {pc['mae']} & {pc['r2']} & -- & -- \\\\"]
    (ROOT / "results_es" / "summary" / "training_budget.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    tex = ("\\begin{table}[!htbp]\n\\centering\n"
           "\\caption{Sensitivity to the training budget (pooled test set, 10 seeds, mean $\\pm$ std, watts). "
           "Early stopping is the pre-specified main protocol; the fixed 10-epoch budget is reported as a "
           "sensitivity check. Positive relative differences favour the CNN-LSTM. $R^2$ and training time are means "
           "only. $p_{\\text{flip}}$: exact two-sided paired sign-flip permutation test; W/L: seeds won/lost by the "
           "CNN-LSTM. Within each budget, bold marks the best value in each error and $R^2$ column, with the "
           "persistence reference (bottom row) included in the comparison. Bold does not indicate statistical "
           "significance.}\n"
           "\\label{tab:training_budget}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lccccc}\n\\toprule\n"
           "Model & RMSE (W) & MAE (W) & $R^2$ & Median best epoch & Train time (s) \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    (ROOT / "results_es" / "summary" / "tables" / "table_g_training_budget.tex").write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
