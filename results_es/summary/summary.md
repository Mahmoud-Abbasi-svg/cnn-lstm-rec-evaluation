# Revised results summary (10 seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51])

## Main benchmark (pooled test, watts)

| Model | RMSE (W) | MAE (W) | R2 | SMAPE (%) |
|---|---|---|---|---|
| Baseline LSTM | 348.0 +- 2.4 | 126.3 +- 4.2 | 0.871 +- 0.002 | 33.2 +- 2.9 |
| CNN-LSTM | 349.9 +- 3.9 | 129.3 +- 4.2 | 0.869 +- 0.003 | 33.0 +- 3.5 |
| PatchTST | 370.0 +- 5.0 | 155.9 +- 11.8 | 0.854 +- 0.004 | 45.3 +- 7.7 |
| Persistence | 388.1 | 114.8 | 0.839 | 15.4 |

## Significance (paired over seeds)

### cnn_lstm_vs_baseline_lstm

| Metric | Rel. impr. % | d | W/T/L | p_sign | p_flip |
|---|---|---|---|---|---|
| rmse | -0.56 | -0.45 | 4/0/6 | 0.7539 | 0.1777 |
| mae | -2.45 | -0.60 | 2/0/8 | 0.1094 | 0.0957 |
| r2 | -0.17 | -0.45 | 4/0/6 | 0.7539 | 0.1777 |
| smape | 0.64 | 0.06 | 5/0/5 | 1.0000 | 0.8340 |

### cnn_lstm_vs_patchtst

| Metric | Rel. impr. % | d | W/T/L | p_sign | p_flip |
|---|---|---|---|---|---|
| rmse | 5.44 | 4.00 | 10/0/0 | 0.0020 | 0.0020 |
| mae | 17.04 | 1.95 | 10/0/0 | 0.0020 | 0.0020 |
| r2 | 1.81 | 3.94 | 10/0/0 | 0.0020 | 0.0020 |
| smape | 27.18 | 1.37 | 10/0/0 | 0.0020 | 0.0020 |

- Baseline LSTM vs persistence: rmse +10.34% (W/L 10/0, p_sign=0.002); mae -9.96% (W/L 0/10, p_sign=0.002); r2 +3.75% (W/L 10/0, p_sign=0.002); smape -114.71% (W/L 0/10, p_sign=0.002)
- CNN-LSTM vs persistence: rmse +9.84% (W/L 10/0, p_sign=0.002); mae -12.65% (W/L 0/10, p_sign=0.002); r2 +3.58% (W/L 10/0, p_sign=0.002); smape -113.35% (W/L 0/10, p_sign=0.002)
- PatchTST vs persistence: rmse +4.65% (W/L 10/0, p_sign=0.002); mae -35.79% (W/L 0/10, p_sign=0.002); r2 +1.74% (W/L 10/0, p_sign=0.002); smape -192.97% (W/L 0/10, p_sign=0.002)

## FFT ablation (CNN-LSTM, watts)

| Mode | RMSE | MAE | R2 | SMAPE |
|---|---|---|---|---|
| nofft | 350.2 +- 3.7 | 129.1 +- 4.3 | 0.869 +- 0.003 | 35.1 +- 3.9 |
| fft_real | 350.2 +- 4.1 | 134.5 +- 7.4 | 0.869 +- 0.003 | 35.8 +- 3.3 |
| fft_imag | 349.1 +- 4.5 | 126.7 +- 3.1 | 0.870 +- 0.003 | 32.7 +- 3.0 |
| fft_both | 349.9 +- 3.9 | 129.3 +- 4.2 | 0.869 +- 0.003 | 33.0 +- 3.5 |
- fft_real vs nofft: rmse -0.00% (p_flip=0.996, W/L 5/5); mae -4.19% (p_flip=0.057, W/L 4/6); r2 -0.00% (p_flip=0.996, W/L 5/5); smape -1.82% (p_flip=0.582, W/L 6/4)
- fft_imag vs nofft: rmse +0.32% (p_flip=0.346, W/L 5/5); mae +1.79% (p_flip=0.197, W/L 6/4); r2 +0.10% (p_flip=0.348, W/L 5/5); smape +6.95% (p_flip=0.176, W/L 6/4)
- fft_both vs nofft: rmse +0.09% (p_flip=0.668, W/L 4/6); mae -0.22% (p_flip=0.893, W/L 6/4); r2 +0.03% (p_flip=0.670, W/L 4/6); smape +6.21% (p_flip=0.289, W/L 7/3)

## Households (MAE W, mean over seeds)

| House | Baseline LSTM | CNN-LSTM | PatchTST | Persistence |
|---|---|---|---|---|
| H1 | 57.0 | 58.2 | 88.2 | 35.6 |
| H2 | 110.1 | 114.5 | 132.3 | 108.1 |
| H3 | 102.4 | 105.9 | 132.4 | 98.9 |
| H4 | 345.4 | 348.8 | 378.7 | 347.8 |
| H5 | 55.1 | 57.2 | 75.9 | 43.4 |
| H6 | 133.3 | 135.1 | 160.1 | 125.9 |
| H7 | 135.7 | 138.1 | 168.2 | 118.5 |
| H8 | 97.1 | 101.1 | 125.5 | 82.6 |
| H9 | 82.1 | 84.7 | 118.0 | 62.7 |
| H10 | 141.3 | 146.7 | 176.9 | 120.8 |

## Robustness (MAE W mean, degradation vs clean %)

| Scenario | Baseline LSTM | CNN-LSTM | PatchTST |
|---|---|---|---|
| clean | 126.3 (+0.00%) | 129.3 (+0.00%) | 155.9 (+0.00%) |
| missing_weather_5 | 126.4 (+0.10%) | 130.3 (+0.76%) | 157.3 (+0.94%) |
| missing_weather_10 | 126.5 (+0.18%) | 131.2 (+1.47%) | 158.6 (+1.80%) |
| missing_weather_15 | 126.6 (+0.26%) | 132.0 (+2.08%) | 159.7 (+2.50%) |
| missing_weather_20 | 126.6 (+0.30%) | 132.7 (+2.56%) | 160.6 (+3.10%) |
| noise_05 | 136.2 (+7.88%) | 139.1 (+7.58%) | 174.6 (+12.15%) |
| noise_10 | 154.7 (+22.57%) | 158.0 (+22.14%) | 198.3 (+27.51%) |
| noise_15 | 174.0 (+37.84%) | 178.4 (+37.95%) | 220.6 (+41.95%) |
| noise_20 | 192.6 (+52.64%) | 200.7 (+55.21%) | 240.0 (+54.52%) |

## Cost

- Baseline LSTM: 87361 params, train 131 +- 33 s, best epochs [34, 30, 44, 35, 34, 20, 40, 50, 25, 20], epochs run [39, 35, 49, 40, 39, 25, 45, 50, 30, 25]
- CNN-LSTM: 258081 params, train 139 +- 40 s, best epochs [19, 6, 17, 30, 26, 20, 18, 19, 27, 20], epochs run [24, 11, 22, 35, 31, 25, 23, 24, 32, 25]
- PatchTST: 76993 params, train 184 +- 40 s, best epochs [15, 20, 7, 15, 12, 20, 14, 10, 17, 20], epochs run [20, 25, 12, 20, 17, 25, 19, 15, 22, 25]
- Hardware: {'python': '3.13.5', 'torch': '2.15.0+cu132', 'platform': 'Linux-5.14.0-687.33.1.el9_8.x86_64-x86_64-with-glibc2.34', 'cpu': 'x86_64', 'device': 'cuda', 'gpu': 'NVIDIA H100 80GB HBM3', 'gpu_memory_gb': 79.17, 'cuda': '13.2'}
