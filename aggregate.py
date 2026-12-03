"""Aggregate revised per-seed results into summaries, significance tests and LaTeX tables."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ["baseline_lstm", "cnn_lstm", "patchtst"]
LABEL = {"baseline_lstm": "Baseline LSTM", "cnn_lstm": "CNN-LSTM", "patchtst": "PatchTST",
         "persistence": "Persistence (reference)"}
LOWER = {"mse", "rmse", "mae", "smape"}
METRICS = ["rmse", "mae", "r2", "smape"]
ABL_MODES = ["nofft", "fft_real", "fft_imag", "fft_both"]


# --------------------------------------------------------------------------- stats

def sign_test_p(diff):
    d = diff[np.abs(diff) > 1e-15]
    n = d.size
    if n == 0:
        return 1.0
    k = min(int((d > 0).sum()), n - int((d > 0).sum()))
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))


def sign_flip_p(diff):
    d = diff[np.abs(diff) > 1e-15]
    n = d.size
    if n == 0:
        return 1.0
    obs = abs(d.mean())
    cnt = sum(abs(np.mean(d * np.array(s))) >= obs - 1e-15 for s in product([-1.0, 1.0], repeat=n))
    return float(cnt / 2 ** n)


def paired(ref, cand, metric):
    ref, cand = np.asarray(ref, float), np.asarray(cand, float)
    diff = (ref - cand) if metric in LOWER else (cand - ref)
    sd = diff.std(ddof=1) if diff.size > 1 else 0.0
    rm = ref.mean()
    rel = 100.0 * diff.mean() / abs(rm) if abs(rm) > 1e-12 else float("nan")
    return {"n": int(diff.size), "ref_mean": float(rm), "cand_mean": float(cand.mean()),
            "rel_improvement_pct": float(rel), "mean_delta": float(diff.mean()),
            "cohens_d": float(diff.mean() / sd) if sd > 1e-15 else 0.0,
            "wins": int((diff > 0).sum()), "ties": int((np.abs(diff) <= 1e-15).sum()),
            "losses": int((diff < 0).sum()), "p_sign": sign_test_p(diff), "p_flip": sign_flip_p(diff)}


def ms(vals):
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0}


# --------------------------------------------------------------------------- load

def load(dir_):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(dir_.glob("*.json"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()
    res_dir, out_dir = ROOT / args.results, ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    main_runs = sorted(load(res_dir / "main"), key=lambda r: r["config"]["seed"])
    abl_runs = load(res_dir / "ablation")
    seeds = [r["config"]["seed"] for r in main_runs]
    models = [m for m in MODELS if all(m in r["models"] for r in main_runs)]
    S = {"seeds": seeds, "n_seeds": len(seeds)}

    # ---- data / hardware
    r0 = main_runs[0]
    S["split_stats"] = r0["split_stats"]
    S["windows"] = r0["windows"]
    S["hardware"] = r0["hardware"]
    S["config"] = {k: r0["config"][k] for k in ["days", "seq_length", "epochs", "batch_size",
                                                "train_stride", "fft", "users", "features"]}
    S["params"] = {m: r0["models"][m]["params"] for m in models}
    S["lr"] = {m: r0["models"][m].get("lr") for m in models}
    S["train_seconds"] = {m: ms([r["models"][m]["train_seconds"] for r in main_runs]) for m in models}
    S["best_epoch"] = {m: [r["models"][m]["best_epoch"] for r in main_runs] for m in models}
    S["epochs_run"] = {m: [r["models"][m].get("epochs_run", r0["config"]["epochs"]) for r in main_runs]
                       for m in models}
    S["patience"] = r0["config"].get("patience")

    # ---- main benchmark (pooled, watts)
    def pooled(m, met, unit="pooled_watts"):
        return [r["models"][m]["test"][unit][met] for r in main_runs]

    S["main"] = {m: {met: ms(pooled(m, met)) for met in METRICS} for m in models}
    S["main_scaled"] = {m: {met: ms(pooled(m, met, "pooled_scaled")) for met in ["mse", "mae", "r2"]}
                        for m in models}
    S["persistence"] = {met: r0["persistence"]["pooled_watts"][met] for met in METRICS}

    # ---- significance
    S["significance"] = {}
    for ref in [m for m in models if m != "cnn_lstm"]:
        S["significance"][f"cnn_lstm_vs_{ref}"] = {
            met: paired(pooled(ref, met), pooled("cnn_lstm", met), met) for met in METRICS}
    S["vs_persistence"] = {m: {met: paired([S["persistence"][met]] * len(main_runs), pooled(m, met), met)
                               for met in METRICS} for m in models}

    # ---- households (mean over seeds of per-household metrics, watts)
    users = r0["config"]["users"]
    S["household"] = {}
    for u in users:
        S["household"][u] = {m: {met: ms([r["models"][m]["test"]["per_household_watts"][u][met]
                                          for r in main_runs]) for met in METRICS} for m in models}
        S["household"][u]["persistence"] = {met: r0["persistence"]["per_household_watts"][u][met]
                                            for met in METRICS}
    # Descriptive profile of each household over the study period (raw watts).
    import pandas as pd
    from common import DATA_PATH, load_household, load_weather
    days = int(r0["config"]["days"])
    weather = load_weather(DATA_PATH, days * 1440 + 120)
    S["household_profile"] = {}
    for u in users:
        df = load_household(DATA_PATH, u, weather, days * 1440 + 120)
        df = df[df["date"] < df["date"].iloc[0] + pd.Timedelta(days=days)]
        c = df["consumption_w"]
        S["household_profile"][u] = {
            "mean_w": float(c.mean()), "std_w": float(c.std()), "median_w": float(c.median()),
            "p99_w": float(c.quantile(0.99)), "zero_share": float((c == 0).mean()),
            "minute_abs_change_mean_w": float(c.diff().abs().mean()),
            "has_pv": bool(df["production_w"].max() > 0)}
    S["household_macro"] = {m: {met: ms([np.mean([r["models"][m]["test"]["per_household_watts"][u][met]
                                                  for u in users]) for r in main_runs])
                                for met in METRICS} for m in models}

    # ---- robustness
    scen = list(r0["models"][models[0]]["robustness"].keys())
    S["robustness"] = {}
    for s in scen:
        S["robustness"][s] = {m: {met: ms([r["models"][m]["robustness"][s]["pooled_watts"][met]
                                           for r in main_runs]) for met in ["mae", "rmse", "smape", "r2"]}
                              for m in models}
        for m in models:
            clean = np.array([r["models"][m]["robustness"]["clean"]["pooled_watts"]["mae"] for r in main_runs])
            cur = np.array([r["models"][m]["robustness"][s]["pooled_watts"]["mae"] for r in main_runs])
            S["robustness"][s][m]["mae_degradation_pct"] = float(100 * np.mean((cur - clean) / clean))

    # ---- ablation (fft_both = CNN-LSTM from main runs, identical seeding)
    abl = {mode: {} for mode in ABL_MODES}
    for r in main_runs:
        abl["fft_both"][r["config"]["seed"]] = r["models"]["cnn_lstm"]["test"]["pooled_watts"]
    for r in abl_runs:
        abl[r["config"]["feature_mode"]][r["config"]["seed"]] = r["models"]["cnn_lstm"]["test"]["pooled_watts"]
    S["ablation"], S["ablation_significance"] = {}, {}
    for mode in ABL_MODES:
        if abl[mode]:
            S["ablation"][mode] = {met: ms([v[met] for v in abl[mode].values()]) for met in METRICS}
            S["ablation"][mode]["seeds"] = sorted(abl[mode])
    if abl["nofft"]:
        for mode in ABL_MODES[1:]:
            shared = sorted(set(abl["nofft"]) & set(abl[mode]))
            if shared:
                S["ablation_significance"][mode] = {
                    met: paired([abl["nofft"][s][met] for s in shared], [abl[mode][s][met] for s in shared], met)
                    for met in METRICS}

    (out_dir / "summary.json").write_text(json.dumps(S, indent=2), encoding="utf-8")
    write_markdown(S, models, out_dir / "summary.md")
    write_latex(S, models, out_dir / "tables")
    print(f"Wrote {out_dir}")


# --------------------------------------------------------------------------- output

def f(x, nd=1):
    return f"{x:.{nd}f}"


def tex(s):
    return s.replace("_", "\\_")


def pm(d, nd=1):
    return f"{d['mean']:.{nd}f} $\\pm$ {d['std']:.{nd}f}"


def sgn(x, nd=2):
    """Signed number for LaTeX: '+0.32', '$-4.19$', and '0.00' when it rounds to zero."""
    s = f"{x:+.{nd}f}"
    if float(s) == 0:
        return f"{0:.{nd}f}"
    return f"${s}$" if s.startswith("-") else s


def best_set(values, nd, higher=False):
    """Indices of the best value(s) after rounding to the displayed precision (ties all count)."""
    r = [float(f"{v:.{nd}f}") for v in values]
    target = max(r) if higher else min(r)
    return {i for i, v in enumerate(r) if v == target}


def bold(cell, on):
    return f"\\textbf{{{cell}}}" if on else cell


ND = {"rmse": 1, "mae": 1, "r2": 3, "smape": 1}


def write_markdown(S, models, path):
    L = [f"# Revised results summary ({S['n_seeds']} seeds: {S['seeds']})", ""]
    L += ["## Main benchmark (pooled test, watts)", "",
          "| Model | RMSE (W) | MAE (W) | R2 | SMAPE (%) |", "|---|---|---|---|---|"]
    for m in models:
        d = S["main"][m]
        L.append(f"| {LABEL[m]} | " + " | ".join(
            f"{d[k]['mean']:.{3 if k == 'r2' else 1}f} +- {d[k]['std']:.{3 if k == 'r2' else 1}f}" for k in METRICS) + " |")
    p = S["persistence"]
    L.append(f"| Persistence | {p['rmse']:.1f} | {p['mae']:.1f} | {p['r2']:.3f} | {p['smape']:.1f} |")
    L += ["", "## Significance (paired over seeds)", ""]
    for name, block in S["significance"].items():
        L += [f"### {name}", "", "| Metric | Rel. impr. % | d | W/T/L | p_sign | p_flip |", "|---|---|---|---|---|---|"]
        for met, r in block.items():
            L.append(f"| {met} | {r['rel_improvement_pct']:.2f} | {r['cohens_d']:.2f} | "
                     f"{r['wins']}/{r['ties']}/{r['losses']} | {r['p_sign']:.4f} | {r['p_flip']:.4f} |")
        L.append("")
    for m, block in S["vs_persistence"].items():
        L.append(f"- {LABEL[m]} vs persistence: " + "; ".join(
            f"{met} {r['rel_improvement_pct']:+.2f}% (W/L {r['wins']}/{r['losses']}, p_sign={r['p_sign']:.3f})"
            for met, r in block.items()))
    L += ["", "## FFT ablation (CNN-LSTM, watts)", "", "| Mode | RMSE | MAE | R2 | SMAPE |", "|---|---|---|---|---|"]
    for mode, d in S["ablation"].items():
        L.append(f"| {mode} | " + " | ".join(f"{d[k]['mean']:.{3 if k == 'r2' else 1}f} +- "
                                              f"{d[k]['std']:.{3 if k == 'r2' else 1}f}" for k in METRICS) + " |")
    for mode, block in S["ablation_significance"].items():
        L.append(f"- {mode} vs nofft: " + "; ".join(
            f"{met} {r['rel_improvement_pct']:+.2f}% (p_flip={r['p_flip']:.3f}, W/L {r['wins']}/{r['losses']})"
            for met, r in block.items()))
    L += ["", "## Households (MAE W, mean over seeds)", "",
          "| House | " + " | ".join(LABEL[m] for m in models) + " | Persistence |",
          "|---|" + "---|" * (len(models) + 1)]
    for u, d in S["household"].items():
        L.append(f"| {u} | " + " | ".join(f"{d[m]['mae']['mean']:.1f}" for m in models)
                 + f" | {d['persistence']['mae']:.1f} |")
    L += ["", "## Robustness (MAE W mean, degradation vs clean %)", "",
          "| Scenario | " + " | ".join(LABEL[m] for m in models) + " |", "|---|" + "---|" * len(models)]
    for s, d in S["robustness"].items():
        L.append(f"| {s} | " + " | ".join(f"{d[m]['mae']['mean']:.1f} ({d[m]['mae_degradation_pct']:+.2f}%)"
                                         for m in models) + " |")
    L += ["", "## Cost", ""]
    for m in models:
        L.append(f"- {LABEL[m]}: {S['params'][m]} params, train {S['train_seconds'][m]['mean']:.0f} +- "
                 f"{S['train_seconds'][m]['std']:.0f} s, best epochs {S['best_epoch'][m]}, "
                 f"epochs run {S['epochs_run'][m]}")
    L.append(f"- Hardware: {S['hardware']}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_latex(S, models, tdir):
    tdir.mkdir(parents=True, exist_ok=True)
    n = S["n_seeds"]

    # Table A: dataset and split statistics
    rows, tot = [], {}
    keys = ["rows", "dropped_missing_minutes", "train_windows", "val_windows", "test_windows"]
    for u, s in S["split_stats"].items():
        rows.append(f"{u} & {s['rows']:,} & {s['dropped_missing_minutes']:,} & {s['train_windows']:,} & "
                    f"{s['val_windows']:,} & {s['test_windows']:,} \\\\")
        for k in keys:
            tot[k] = tot.get(k, 0) + s[k]
    rows.append("\\midrule")
    rows.append(f"Total & {tot['rows']:,} & {tot['dropped_missing_minutes']:,} & {tot['train_windows']:,} & "
                f"{tot['val_windows']:,} & {tot['test_windows']:,} \\\\")
    import pandas as pd

    def span(key, i):
        ts = sorted(pd.Timestamp(s[key][i]) for s in S["split_stats"].values())
        a, b = ts[0], ts[-1]
        day = lambda t: f"{t.day} {t.strftime('%B')}"
        if a == b:
            return f"{day(a)} {a.strftime('%H:%M')}"
        if a.date() == b.date():
            return f"between {a.strftime('%H:%M')} and {b.strftime('%H:%M')} on {day(a)}"
        return f"between {day(a)} {a.strftime('%H:%M')} and {day(b)} {b.strftime('%H:%M')}"

    period = ("The 70/15/15 split is applied to each household's own retained rows, so the partition boundaries "
              "differ slightly between households: the training partition ends " + span("train_period", 1)
              + ", the validation partition ends " + span("val_period", 1)
              + ", and the test partition ends on " + span("test_period", 1) + " for every household.")
    (tdir / "table_a_dataset_split.tex").write_text(
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Data used per household (1 January 2020 01:00 to 12 February 2020 00:59, one-minute resolution). "
        "Rows: aligned minutes retained after removing missing power records. Missing min.: minutes without a "
        "power record. Windows: 60-minute input sequences whose inputs and spectral history lie in one "
        f"contiguous segment of a single partition. {period}}}\n"
        "\\label{tab:dataset_split}\n"
        "\\begin{tabular}{lrrrrr}\n\\toprule\n"
        "Household & Rows & Missing min. & Train win. & Val. win. & Test win. \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")

    # Table B: main benchmark
    rows = []
    p = S["persistence"]
    best = {met: best_set([S["main"][m][met]["mean"] for m in models] + [p[met]], ND[met], higher=(met == "r2"))
            for met in METRICS}
    for i, m in enumerate(models):
        d = S["main"][m]
        rows.append(f"{LABEL[m]} & " + " & ".join(bold(pm(d[met], ND[met]), i in best[met]) for met in METRICS)
                    + " \\\\")
    rows.append("\\midrule")
    k_p = len(models)
    rows.append("Persistence ($\\hat{c}_t = c_{t-1}$) & "
                + " & ".join(bold(f(p[met], ND[met]), k_p in best[met]) for met in METRICS) + " \\\\")
    (tdir / "table_b_main_benchmark.tex").write_text(
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Main benchmark on the pooled test set (ten households, {n} seeds, mean $\\pm$ std). "
        "Errors are in watts after inverse scaling. The persistence row is a deterministic reference. "
        "Bold marks the best value in each column (lowest error, highest $R^2$), persistence included; it does "
        "not indicate statistical significance (see Table~\\ref{tab:significance}).}\n"
        "\\label{tab:main_benchmark}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccc}\n\\toprule\n"
        "Model & RMSE (W) & MAE (W) & $R^2$ & SMAPE (\\%) \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n", encoding="utf-8")

    # Table C: ablation
    rows = []
    modes = [m for m in ABL_MODES if m in S["ablation"]]
    best = {met: best_set([S["ablation"][m][met]["mean"] for m in modes], ND[met], higher=(met == "r2"))
            for met in METRICS}
    for i, mode in enumerate(modes):
        d = S["ablation"][mode]
        rows.append(f"\\texttt{{{tex(mode)}}} & " + " & ".join(bold(pm(d[met], ND[met]), i in best[met])
                                                              for met in METRICS) + " \\\\")
    rows.append("\\midrule\n\\multicolumn{5}{l}{\\textit{Relative improvement vs \\texttt{nofft} (\\%), "
                "sign-flip $p$ in parentheses:}} \\\\")
    for mode, b in S["ablation_significance"].items():
        rows.append(f"\\texttt{{{tex(mode)}}} & " + " & ".join(
            f"{sgn(b[met]['rel_improvement_pct'])} ({b[met]['p_flip']:.3f})" for met in METRICS) + " \\\\")
    any_sig = any(r["p_flip"] < 0.05 or r["p_sign"] < 0.05
                  for b in S["ablation_significance"].values() for r in b.values())
    null_note = ("" if any_sig else " None of the differences from \\texttt{nofft} is significant under the "
                 "sign test or the sign-flip permutation test.")
    (tdir / "table_c_fft_ablation.tex").write_text(
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Causal spectral-feature ablation for the CNN-LSTM. Upper block: pooled test metrics of the "
        f"four input variants ({n} seeds, mean $\\pm$ std; RMSE and MAE in W); bold marks the best value in "
        "each column. Lower block: relative improvement over \\texttt{nofft} in \\% (positive values mean better "
        "than \\texttt{nofft}), with the exact two-sided paired sign-flip permutation-test $p$-value in "
        f"parentheses.{null_note}}}\n"
        "\\label{tab:fft_ablation}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccc}\n\\toprule\n"
        "Feature mode & RMSE (W) & MAE (W) & $R^2$ & SMAPE (\\%) \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n", encoding="utf-8")

    # Table D: households
    def mae_r2_cells(maes, r2s):
        bm, br = best_set(maes, 1), best_set(r2s, 3, higher=True)
        return ([bold(f"{v:.1f}", i in bm) for i, v in enumerate(maes)],
                [bold(f"{v:.3f}", i in br) for i, v in enumerate(r2s)])

    rows = []
    for u, d in S["household"].items():
        mae_c, r2_c = mae_r2_cells([d[m]["mae"]["mean"] for m in models] + [d["persistence"]["mae"]],
                                   [d[m]["r2"]["mean"] for m in models])
        prof = S["household_profile"][u]
        rows.append(f"{u} & {prof['mean_w']:.0f} & {'yes' if prof['has_pv'] else 'no'} & "
                    + " & ".join(mae_c) + " & " + " & ".join(r2_c) + " \\\\")
    rows.append("\\midrule")
    hm = S["household_macro"]
    pers_macro = float(np.mean([S["household"][u]["persistence"]["mae"] for u in S["household"]]))
    mae_c, r2_c = mae_r2_cells([hm[m]["mae"]["mean"] for m in models] + [pers_macro],
                               [hm[m]["r2"]["mean"] for m in models])
    rows.append("Macro avg. & & & " + " & ".join(mae_c) + " & " + " & ".join(r2_c) + " \\\\")
    k = len(models)
    head = " & ".join(LABEL[m] for m in models)
    (tdir / "table_d_household.tex").write_text(
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Household profile and per-household test MAE (W) and $R^2$, mean over {n} seeds. "
        "Mean load is the average consumption over the 42-day study period. The same trained models as "
        "Table~\\ref{tab:main_benchmark} are evaluated on each household's test segment; the macro average "
        "is the unweighted mean over households, whereas Table~\\ref{tab:main_benchmark} computes each metric "
        "once over all test windows. For MAE the two are almost identical because households contribute "
        "similar numbers of windows; pooled $R^2$ is higher than per-household $R^2$ because the pooled target "
        "variance also contains the differences in load level between households. "
        "In each row, bold marks the lowest MAE (persistence included) and the highest $R^2$ of the learned "
        "models; it does not indicate statistical significance.}\n"
        "\\label{tab:household}\n\\resizebox{\\textwidth}{!}{%\n"
        f"\\begin{{tabular}}{{lcc{'c' * (2 * k + 1)}}}\n\\toprule\n"
        f" & & & \\multicolumn{{{k + 1}}}{{c}}{{MAE (W)}} & \\multicolumn{{{k}}}{{c}}{{$R^2$}} \\\\\n"
        f"\\cmidrule(lr){{4-{k + 4}}}\\cmidrule(lr){{{k + 5}-{2 * k + 4}}}\n"
        f"Household & Mean load (W) & PV & {head} & Persistence & {head} \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n", encoding="utf-8")

    # Table E: robustness
    rows = []
    for s, d in S["robustness"].items():
        name = s.replace("missing_weather_", "Missing weather ").replace("noise_", "Noise $\\sigma$=0.")
        if s.startswith("missing"):
            name += "\\%"
        if s == "clean":
            name = "Clean"
        # Persistence uses only past consumption, which is never perturbed: its MAE is the clean value everywhere.
        pers = S["persistence"]["mae"]
        b = best_set([d[m]["mae"]["mean"] for m in models] + [pers], 1)
        rows.append(f"{name} & " + " & ".join(
            bold(f"{d[m]['mae']['mean']:.1f}", i in b) + f" ({d[m]['mae_degradation_pct']:+.1f}\\%)"
            for i, m in enumerate(models)) + f" & {bold(f'{pers:.1f}', k in b)} (+0.0\\%) \\\\")
    (tdir / "table_e_robustness.tex").write_text(
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Robustness: pooled test MAE in W ({n} seeds, mean) and its change relative to the clean "
        "condition; each percentage is the mean over seeds of the per-seed relative change. Perturbations are "
        "applied to the scaled test inputs only; models are trained on clean data. Persistence uses only the past "
        "consumption, which is not perturbed, so its MAE is the same in every scenario. Bold marks the lowest MAE "
        "in each row, persistence included; it does not indicate statistical significance.}\n"
        "\\label{tab:robustness}\n"
        f"\\begin{{tabular}}{{l{'c' * (k + 1)}}}\n\\toprule\n"
        f"Scenario & {head} & Persistence \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")

    # Table F: significance
    rows = []
    mlabs = {"rmse": "RMSE", "mae": "MAE", "r2": "$R^2$", "smape": "SMAPE"}
    for name, block in S["significance"].items():
        ref = name.replace("cnn_lstm_vs_", "")
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{CNN-LSTM vs {LABEL[ref]}}}}} \\\\")
        for met, r in block.items():
            d_str = f"${r['cohens_d']:.2f}$" if f"{r['cohens_d']:.2f}".startswith("-") else f"{r['cohens_d']:.2f}"
            rows.append(f"{mlabs[met]} & {sgn(r['rel_improvement_pct'])} & {r['p_sign']:.3f} & {r['p_flip']:.3f} & "
                        f"{d_str} & {r['wins']} / {r['ties']} / {r['losses']} \\\\")
    rows.append("\\midrule")
    for m, block in S["vs_persistence"].items():
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{LABEL[m]} vs persistence}}}} \\\\")
        for met, r in block.items():
            rows.append(f"{mlabs[met]} & {sgn(r['rel_improvement_pct'])} & {r['p_sign']:.3f} & -- & -- & "
                        f"{r['wins']} / {r['ties']} / {r['losses']} \\\\")
    (tdir / "table_f_significance.tex").write_text(
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Paired comparisons over {n} seeds. Relative improvement is positive when the first-named "
        "model is better. $p_{\\text{sign}}$: exact two-sided sign test; $p_{\\text{flip}}$: exact two-sided "
        "paired sign-flip permutation test; $d$: Cohen's $d$ of the paired differences; W/T/L: seeds "
        "won/tied/lost by the first-named model. Persistence is deterministic, so the comparisons against it "
        "count how many seeds beat one fixed value; only the sign test is reported for them.}\n"
        "\\label{tab:significance}\n"
        "\\begin{tabular}{lccccc}\n\\toprule\n"
        "Metric & Rel.~impr.~(\\%) & $p_{\\text{sign}}$ & $p_{\\text{flip}}$ & $d$ & W / T / L \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
