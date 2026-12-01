# Revised results summary (10 seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51])

## Main benchmark (pooled test, watts)

| Model | RMSE (W) | MAE (W) | R2 | SMAPE (%) |
|---|---|---|---|---|
| Baseline LSTM | 359.5 +- 2.7 | 136.7 +- 9.2 | 0.862 +- 0.002 | 37.1 +- 5.6 |
| CNN-LSTM | 356.1 +- 2.8 | 134.5 +- 4.6 | 0.865 +- 0.002 | 34.2 +- 2.4 |
| PatchTST | 374.7 +- 3.1 | 163.3 +- 14.2 | 0.850 +- 0.002 | 45.3 +- 4.7 |
| Persistence | 388.1 | 114.8 | 0.839 | 15.4 |

## Significance (paired over seeds)

### cnn_lstm_vs_baseline_lstm

| Metric | Rel. impr. % | d | W/T/L | p_sign | p_flip |
|---|---|---|---|---|---|
| rmse | 0.94 | 1.00 | 8/0/2 | 0.1094 | 0.0137 |
| mae | 1.66 | 0.23 | 5/0/5 | 1.0000 | 0.4863 |
| r2 | 0.30 | 1.00 | 8/0/2 | 0.1094 | 0.0137 |
| smape | 7.75 | 0.48 | 5/0/5 | 1.0000 | 0.1680 |

### cnn_lstm_vs_patchtst

| Metric | Rel. impr. % | d | W/T/L | p_sign | p_flip |
|---|---|---|---|---|---|
| rmse | 4.96 | 5.84 | 10/0/0 | 0.0020 | 0.0020 |
| mae | 17.63 | 1.84 | 10/0/0 | 0.0020 | 0.0020 |
| r2 | 1.70 | 5.82 | 10/0/0 | 0.0020 | 0.0020 |
| smape | 24.46 | 1.79 | 10/0/0 | 0.0020 | 0.0020 |

- Baseline LSTM vs persistence: rmse +7.36% (W/L 10/0, p_sign=0.002); mae -19.10% (W/L 0/10, p_sign=0.002); r2 +2.71% (W/L 10/0, p_sign=0.002); smape -139.89% (W/L 0/10, p_sign=0.002)
- CNN-LSTM vs persistence: rmse +8.24% (W/L 10/0, p_sign=0.002); mae -17.12% (W/L 0/10, p_sign=0.002); r2 +3.02% (W/L 10/0, p_sign=0.002); smape -121.30% (W/L 0/10, p_sign=0.002)
- PatchTST vs persistence: rmse +3.45% (W/L 10/0, p_sign=0.002); mae -42.19% (W/L 0/10, p_sign=0.002); r2 +1.30% (W/L 10/0, p_sign=0.002); smape -192.94% (W/L 0/10, p_sign=0.002)

## FFT ablation (CNN-LSTM, watts)

| Mode | RMSE | MAE | R2 | SMAPE |
|---|---|---|---|---|
| nofft | 356.8 +- 2.3 | 137.6 +- 9.6 | 0.864 +- 0.002 | 38.6 +- 6.8 |
| fft_real | 355.5 +- 2.7 | 138.6 +- 7.4 | 0.865 +- 0.002 | 35.9 +- 3.5 |
| fft_imag | 354.5 +- 3.2 | 136.0 +- 6.9 | 0.866 +- 0.002 | 35.1 +- 3.1 |
| fft_both | 356.1 +- 2.8 | 134.5 +- 4.6 | 0.865 +- 0.002 | 34.2 +- 2.4 |
- fft_real vs nofft: rmse +0.36% (p_flip=0.229, W/L 8/2); mae -0.72% (p_flip=0.764, W/L 4/6); r2 +0.11% (p_flip=0.229, W/L 8/2); smape +7.06% (p_flip=0.287, W/L 6/4)
- fft_imag vs nofft: rmse +0.66% (p_flip=0.021, W/L 8/2); mae +1.12% (p_flip=0.670, W/L 7/3); r2 +0.21% (p_flip=0.021, W/L 8/2); smape +9.15% (p_flip=0.160, W/L 6/4)
- fft_both vs nofft: rmse +0.20% (p_flip=0.506, W/L 6/4); mae +2.25% (p_flip=0.441, W/L 6/4); r2 +0.06% (p_flip=0.506, W/L 6/4); smape +11.42% (p_flip=0.084, W/L 8/2)

## Households (MAE W, mean over seeds)

| House | Baseline LSTM | CNN-LSTM | PatchTST | Persistence |
|---|---|---|---|---|
| H1 | 68.3 | 65.2 | 106.7 | 35.6 |
| H2 | 120.9 | 118.4 | 136.8 | 108.1 |
| H3 | 117.4 | 111.2 | 142.5 | 98.9 |
| H4 | 365.2 | 362.4 | 389.0 | 347.8 |
| H5 | 60.1 | 59.8 | 81.4 | 43.4 |
| H6 | 143.0 | 139.4 | 164.3 | 125.9 |
| H7 | 142.1 | 141.9 | 172.0 | 118.5 |
| H8 | 106.5 | 103.2 | 134.8 | 82.6 |
| H9 | 91.3 | 89.4 | 121.5 | 62.7 |
| H10 | 149.3 | 150.5 | 180.5 | 120.8 |

## Robustness (MAE W mean, degradation vs clean %)

| Scenario | Baseline LSTM | CNN-LSTM | PatchTST |
|---|---|---|---|
| clean | 136.7 (+0.00%) | 134.5 (+0.00%) | 163.3 (+0.00%) |
| missing_weather_5 | 136.9 (+0.14%) | 136.0 (+1.16%) | 164.2 (+0.63%) |
| missing_weather_10 | 137.1 (+0.26%) | 137.4 (+2.15%) | 165.1 (+1.18%) |
| missing_weather_15 | 137.2 (+0.36%) | 138.4 (+2.94%) | 165.6 (+1.57%) |
| missing_weather_20 | 137.3 (+0.45%) | 139.3 (+3.61%) | 166.2 (+1.94%) |
| noise_05 | 145.6 (+6.71%) | 145.2 (+8.01%) | 178.0 (+9.19%) |
| noise_10 | 162.6 (+19.36%) | 165.2 (+22.98%) | 196.6 (+20.90%) |
| noise_15 | 181.1 (+33.07%) | 187.8 (+39.80%) | 212.7 (+31.02%) |
| noise_20 | 199.8 (+46.85%) | 212.4 (+58.14%) | 226.7 (+39.79%) |

## Cost

- Baseline LSTM: 87361 params, train 33 +- 0 s, best epochs [10, 10, 10, 10, 9, 10, 9, 10, 10, 9], epochs run [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
- CNN-LSTM: 258081 params, train 52 +- 1 s, best epochs [10, 6, 10, 10, 10, 10, 10, 9, 10, 9], epochs run [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
- PatchTST: 76993 params, train 92 +- 0 s, best epochs [8, 8, 7, 10, 10, 8, 7, 10, 10, 9], epochs run [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
- Hardware: {'python': '3.13.5', 'torch': '2.15.0+cu132', 'platform': 'Linux-5.14.0-687.33.1.el9_8.x86_64-x86_64-with-glibc2.34', 'cpu': 'x86_64', 'device': 'cuda', 'gpu': 'NVIDIA H100 80GB HBM3', 'gpu_memory_gb': 79.17, 'cuda': '13.2'}
