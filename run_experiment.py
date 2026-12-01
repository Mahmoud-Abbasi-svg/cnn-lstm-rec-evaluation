"""One seed of the revised experiments.

--mode main      Train baseline LSTM, CNN-LSTM and PatchTST on the fft_both
                 feature set. Evaluate pooled + per-household test metrics, a
                 persistence reference, and all robustness scenarios using the
                 same trained models.
--mode ablation  Train only the CNN-LSTM with --feature-mode nofft|fft_real|fft_imag.
                 (fft_both for the ablation is the CNN-LSTM from --mode main;
                 per-model re-seeding makes it the identical run.)
"""

import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from common import (GRAD_CLIP_NORM, MISSING_RATES, MODEL_LR, MODEL_REGISTRY, NOISE_SIGMAS, FFT_BINS, FFT_WINDOW,
                    count_params, evaluate, get_device, load_all, perturb_missing_weather,
                    perturb_sensor_noise, predict, save_json, select_features, set_seed, stack, train_model)

ROOT = Path(__file__).resolve().parent


def hardware_info(device):
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
            "cpu": platform.processor(), "device": str(device)}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu": p.name, "gpu_memory_gb": round(p.total_memory / 2**30, 2),
                     "cuda": torch.version.cuda})
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "ablation"], default="main")
    ap.add_argument("--feature-mode", default="fft_both", choices=["nofft", "fft_real", "fft_imag", "fft_both"])
    ap.add_argument("--users", default=",".join(f"H{i}" for i in range(1, 11)))
    ap.add_argument("--days", type=int, default=42)
    ap.add_argument("--seq-length", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=10, help="maximum number of epochs")
    ap.add_argument("--patience", type=int, default=None,
                    help="early stopping: stop after this many epochs without validation improvement")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None, help="override the per-model learning rate")
    ap.add_argument("--train-stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="baseline_lstm,cnn_lstm,patchtst")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    if args.mode == "ablation":
        models = ["cnn_lstm"]
        tag = f"ablation_{args.feature_mode}_seed{args.seed}"
    else:
        args.feature_mode = "fft_both"
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        tag = f"main_seed{args.seed}"

    device = get_device()
    features = select_features(args.feature_mode)
    users = [u.strip() for u in args.users.split(",") if u.strip()]
    print(f"[{tag}] device={device} features={len(features)}")

    t0 = time.perf_counter()
    hh = load_all(users, args.days, features, args.seq_length)
    x_tr, y_tr, _ = stack(hh, "train", stride=args.train_stride)
    x_va, y_va, _ = stack(hh, "val")
    x_te, y_te, owners_te = stack(hh, "test")
    row_medians = np.stack([h.x_median_scaled for h in hh])[owners_te].astype(np.float32)
    for h in hh:  # free the per-household window copies; stacked arrays are kept
        h.x = {}
    print(f"windows train={len(x_tr)} val={len(x_va)} test={len(x_te)} (load {time.perf_counter() - t0:.0f}s)")

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {**vars(args), "features": features, "users": users,
                   "fft": {"window": FFT_WINDOW, "bins": list(FFT_BINS), "causal": True},
                   "split_policy": "chronological 70/15/15 per household; scalers fit on train rows only; "
                                   "windows and FFT histories never cross a gap or a partition boundary"},
        "hardware": hardware_info(device),
        "split_stats": {h.user: h.stats for h in hh},
        "windows": {"train": int(len(x_tr)), "val": int(len(x_va)), "test": int(len(x_te))},
        "models": {},
    }

    # Persistence reference: y_hat(t) = consumption at the last input step (t-1).
    if args.mode == "main":
        persist = np.concatenate([h.y_last["test"] for h in hh])
        result["persistence"] = evaluate(persist, hh, "test", owners_te)

    # Robustness scenarios are generated on demand from a fixed per-scenario RNG
    # seed, so every model sees exactly the same perturbed inputs.
    scenarios = {}
    if args.mode == "main":
        for s_i, rate in enumerate(MISSING_RATES):
            scenarios[f"missing_weather_{int(round(rate * 100))}"] = (
                lambda r=rate, s=s_i: perturb_missing_weather(
                    x_te, features, row_medians, r, np.random.default_rng(args.seed * 1000 + s)))
        for s_i, sigma in enumerate(NOISE_SIGMAS):
            scenarios[f"noise_{int(round(sigma * 100)):02d}"] = (
                lambda sg=sigma, s=s_i: perturb_sensor_noise(
                    x_te, features, sg, np.random.default_rng(args.seed * 1000 + 100 + s)))

    preds_to_save = {}
    for name in models:
        set_seed(args.seed)
        model = MODEL_REGISTRY[name](len(features), args.seq_length)
        lr = args.lr if args.lr is not None else MODEL_LR[name]
        print(f"\n[{tag}] training {name} ({count_params(model)} params)")
        train_info = train_model(model, x_tr, y_tr, x_va, y_va, args.epochs, args.batch_size,
                                 lr, args.seed, device, patience=args.patience)
        t_inf = time.perf_counter()
        pred = predict(model, x_te, device)
        infer_s = time.perf_counter() - t_inf
        entry = {"params": count_params(model), "lr": lr, "grad_clip_norm": GRAD_CLIP_NORM, **train_info,
                 "test_inference_seconds": infer_s,
                 "test": evaluate(pred, hh, "test", owners_te)}
        if scenarios:
            entry["robustness"] = {"clean": {"pooled_scaled": entry["test"]["pooled_scaled"],
                                             "pooled_watts": entry["test"]["pooled_watts"]}}
            for s_name, make in scenarios.items():
                xs = make()
                ev = evaluate(predict(model, xs, device), hh, "test", owners_te)
                del xs
                entry["robustness"][s_name] = {"pooled_scaled": ev["pooled_scaled"],
                                               "pooled_watts": ev["pooled_watts"]}
        result["models"][name] = entry
        preds_to_save[name] = pred.astype(np.float32)
        pw = entry["test"]["pooled_watts"]
        print(f"[{tag}] {name}: MAE={pw['mae']:.1f} W RMSE={pw['rmse']:.1f} W R2={pw['r2']:.3f} "
              f"(best epoch {train_info['best_epoch']}, {train_info['train_seconds']:.0f}s)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_dir = ROOT / args.out_dir / ("main" if args.mode == "main" else "ablation")
    save_json(result, out_dir / f"{tag}.json")
    np.savez_compressed(out_dir / f"{tag}_test_predictions.npz", y_true=y_te.reshape(-1),
                        owners=owners_te, **preds_to_save)
    print(f"\n[{tag}] saved {out_dir / (tag + '.json')}  total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
