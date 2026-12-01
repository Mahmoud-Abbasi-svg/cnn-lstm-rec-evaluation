# Leakage-free evaluation of a hybrid CNN-LSTM with causal Fourier features

Code, configurations and per-seed results for the article

> M. Abbasi, A. Carrera González, D. Valdeolmillos, J. M. Corchado and J. Prieto,
> *A Leakage-Free Evaluation of a Hybrid CNN-LSTM with Causal Fourier Features for Minute-Level Forecasting
> of Domestic Consumption in Renewable Energy Communities* (Logic Journal of the IGPL, under review).

The study forecasts the one-minute-ahead consumption of ten households of the StoreNet energy community
(Ireland, 1 January to 12 February 2020). It compares a hybrid CNN-LSTM with causal short-time Fourier
features against a baseline LSTM, a PatchTST-style Transformer and a persistence forecast, over ten training
seeds, with a spectral-feature ablation, per-household and robustness analyses, an error breakdown by
consumption step size and a training-budget sensitivity check.

## Protocol in brief

- Chronological 70/15/15 train/validation/test split per household; min-max scalers fitted on training rows only.
- Missing power records are dropped, never interpolated. Input windows (60 minutes) and the 60-minute history
  behind the spectral channels never cross a data gap or a partition boundary.
- Spectral channels: real parts of bins k = 0..3 and imaginary parts of bins k = 1..3 of a DFT over the trailing
  60 minutes of consumption, attached to the minute at which the window ends (causal, time-aligned).
- Inputs per minute: 7 exogenous channels (PV production, battery charge/discharge, 4 weather variables),
  past consumption, and the 7 spectral channels (15 in total for `fft_both`).
- Training: Adam, MSE loss on the scaled target, batch 256, gradient-norm clipping 1.0, learning rate 1e-3
  (LSTM, CNN-LSTM) or 1e-4 (PatchTST), seeds 42-51 with re-seeding before each model.
  Main protocol: early stopping (max 50 epochs, patience 5, best validation checkpoint).
  Sensitivity check: fixed 10 epochs.
- Metrics in watts after inverse scaling; paired exact sign test and sign-flip permutation test over seeds.

## Repository layout

| Path | Content |
|---|---|
| `common.py` | data loading, causal spectral features, window construction, models, training, metrics, perturbations |
| `run_experiment.py` | one seed of one experiment (`--mode main` or `--mode ablation --feature-mode ...`) |
| `aggregate.py` | summaries, significance tests and LaTeX Tables 1, 2, 3, 6, 7, 8 of the paper |
| `compare_budgets.py` | Table 4 (fixed 10 epochs vs early stopping) |
| `error_regimes.py` | Table 5 (error by one-minute step size) |
| `make_figures.py` | Figures 2-6 |
| `run_local.sh`, `slurm/` | campaign runners (single machine or SLURM job array) and the 40 task lines per campaign |
| `results_es/` | **main results** (early stopping): per-seed JSON files, test predictions (`.npz`), `summary/`, `figures/` |
| `results/` | sensitivity check (fixed 10 epochs), same layout |
| `data/` | place the StoreNet CSV files here (see `data/README.md`) |

Each per-seed JSON records the full configuration, the hardware and software versions, split statistics, the
training history of every model and all test metrics (pooled and per household, scaled and in watts).

| Paper | File |
|---|---|
| Table 1 (data and split) | `results_es/summary/tables/table_a_dataset_split.tex` |
| Table 2 (main benchmark) | `results_es/summary/tables/table_b_main_benchmark.tex` |
| Table 3 (paired comparisons) | `results_es/summary/tables/table_f_significance.tex` |
| Table 4 (training budget) | `results_es/summary/tables/table_g_training_budget.tex` |
| Table 5 (error by step size) | `results_es/summary/tables/table_h_error_regimes.tex` |
| Table 6 (spectral ablation) | `results_es/summary/tables/table_c_fft_ablation.tex` |
| Table 7 (households) | `results_es/summary/tables/table_d_household.tex` |
| Table 8 (robustness) | `results_es/summary/tables/table_e_robustness.tex` |
| Figures 2-6 | `results_es/figures/fig_main_seedwise.png`, `fig_example.png`, `fig_ablation.png`, `fig_household.png`, `fig_robustness.png` |

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch   # choose the build matching your CUDA version: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
# put H1_W.csv ... H10_W.csv and weather.csv in data/ (or set DCAI_DATA)

# 1. train and evaluate (40 runs per campaign)
bash run_local.sh es          # or: sbatch --export=ALL,CAMPAIGN=es slurm/run_array.slurm
bash run_local.sh fixed10     # or: sbatch --export=ALL,CAMPAIGN=fixed10 slurm/run_array.slurm

# 2. summaries, tables and figures
python aggregate.py --results results    --out results/summary
python aggregate.py --results results_es --out results_es/summary
python compare_budgets.py
python error_regimes.py results_es
python make_figures.py results_es
```

Step 2 needs no retraining: it works on the result files included here. It does need the StoreNet CSVs in
`data/`, because `aggregate.py` reads them for the household profile of Table 7, `error_regimes.py` for Table 5
and `make_figures.py` for Figure 3.

The published runs used one NVIDIA H100 80 GB GPU per run, Python 3.13.5, PyTorch 2.15.0 and CUDA 13.2, with
cuDNN in deterministic mode. Re-running on the same software and hardware reproduces the per-seed results;
other GPUs or library versions give small numerical differences. With early stopping, mean training times per
model on the H100 were 131 s (LSTM), 139 s (CNN-LSTM) and 184 s (PatchTST).

## Licence

The code is released under the MIT licence (see `LICENSE`). The StoreNet data are not included; see `data/README.md`.

## Citation

If you use this code or these results, please cite the article above and the StoreNet data descriptor:
R. Trivedi et al., *Comprehensive dataset on electrical load profiles for energy community in Ireland*,
Scientific Data 11, 621 (2024), https://doi.org/10.1038/s41597-024-03454-2.
