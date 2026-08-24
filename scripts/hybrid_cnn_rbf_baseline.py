"""Fuse leakage-safe engineered features with frozen compact CNN features for RBF-SVM."""

import argparse
import json
import os

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

try:
    from scripts.compact_vigilance_baselines import (
        VigilanceDataset,
        build_model,
        compute_metrics,
        electrode_coordinates,
        load_data,
        split_by_subject,
    )
    from scripts.svm_vigilance_baseline import extract_features
except ImportError:  # Direct execution: python scripts/hybrid_cnn_rbf_baseline.py
    from compact_vigilance_baselines import (
        VigilanceDataset,
        build_model,
        compute_metrics,
        electrode_coordinates,
        load_data,
        split_by_subject,
    )
    from svm_vigilance_baseline import extract_features


@torch.no_grad()
def extract_neural_features(model, features, labels, subjects, device, batch_size):
    dataset = VigilanceDataset(features, labels, subjects, np.arange(len(features)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    model.eval()
    output = []
    for batch, _, _ in loader:
        output.append(model.forward_features(batch.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(output).astype(np.float32)


def fused_features(engineered, neural, engineered_scaler, neural_scaler, alpha):
    engineered_scaled = engineered_scaler.transform(engineered).astype(np.float32)
    neural_scaled = neural_scaler.transform(neural).astype(np.float32) * alpha
    return np.concatenate([engineered_scaled, neural_scaled], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="converted_vigilance_realistic")
    parser.add_argument("--checkpoint", default="baseline/results/compact_vigilance/freq_spatial_lstm_best.pt")
    parser.add_argument("--alphas", default="0,0.05,0.1,0.3,1")
    parser.add_argument("--search_samples", type=int, default=5000)
    parser.add_argument(
        "--selection_margin", type=float, default=0.03,
        help="Minimum validation macro-subject balanced-accuracy gain required to leave alpha=0 fallback",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="baseline/results/hybrid_cnn_rbf")
    args = parser.parse_args()

    raw, labels, subjects, config = load_data(args.data_dir)
    split_indices, split_subjects = split_by_subject(subjects, args.seed)
    train_idx, val_idx, test_idx = split_indices
    rows, cols = electrode_coordinates(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model_config = checkpoint["model_config"]
    model = build_model(
        "freq_spatial_lstm", raw.shape, rows, cols,
        model_config["hidden_size"], model_config["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)

    print("Extracting 255 engineered features...", flush=True)
    engineered = extract_features(raw, config)
    print("Extracting 32 frozen neural features...", flush=True)
    neural = extract_neural_features(model, raw, labels, subjects, device, args.batch_size)
    print(f"features: engineered={engineered.shape}, neural={neural.shape}", flush=True)

    engineered_scaler = StandardScaler().fit(engineered[train_idx])
    neural_scaler = StandardScaler().fit(neural[train_idx])
    strata = np.char.add(
        np.char.add(subjects[train_idx].astype(str), "_"), labels[train_idx].astype(str)
    )
    if 0 < args.search_samples < len(train_idx):
        search_idx, _ = train_test_split(
            train_idx, train_size=args.search_samples, random_state=args.seed, stratify=strata
        )
    else:
        search_idx = train_idx

    alphas = [float(value) for value in args.alphas.split(",")]
    candidates = []
    for alpha in alphas:
        fused = fused_features(engineered, neural, engineered_scaler, neural_scaler, alpha)
        svm = SVC(C=0.1, gamma=0.01, kernel="rbf", class_weight="balanced", cache_size=4096)
        svm.fit(fused[search_idx], labels[search_idx])
        probabilities = 1.0 / (1.0 + np.exp(-svm.decision_function(fused[val_idx])))
        val = compute_metrics(labels[val_idx], probabilities, subjects[val_idx])
        candidates.append((alpha, val))
        print(f"alpha={alpha:g} val_acc={val['accuracy']:.4f} val_bal={val['balanced_accuracy']:.4f} "
              f"val_msbal={val['macro_subject_balanced_accuracy']:.4f} val_f1={val['f1']:.4f} "
              f"val_auc={val['roc_auc']:.4f}", flush=True)

    unconstrained_alpha, unconstrained_val = max(
        candidates,
        key=lambda item: (
            item[1]["macro_subject_balanced_accuracy"],
            item[1]["macro_subject_f1"],
            item[1]["roc_auc"],
        ),
    )
    fallback_alpha, fallback_val = next(item for item in candidates if item[0] == 0.0)
    validation_gain = (
        unconstrained_val["macro_subject_balanced_accuracy"]
        - fallback_val["macro_subject_balanced_accuracy"]
    )
    if unconstrained_alpha != 0.0 and validation_gain < args.selection_margin:
        best_alpha, best_val = fallback_alpha, fallback_val
        fallback_reason = (
            f"fusion gain {validation_gain:.6f} < required margin {args.selection_margin:.6f}"
        )
    else:
        best_alpha, best_val = unconstrained_alpha, unconstrained_val
        fallback_reason = None
    # Keep validation untouched by final fitting; it was used for alpha selection.
    fused = fused_features(engineered, neural, engineered_scaler, neural_scaler, best_alpha)
    final_svm = SVC(C=0.1, gamma=0.01, kernel="rbf", class_weight="balanced", cache_size=4096)
    final_svm.fit(fused[train_idx], labels[train_idx])
    test_probabilities = 1.0 / (1.0 + np.exp(-final_svm.decision_function(fused[test_idx])))
    test = compute_metrics(labels[test_idx], test_probabilities, subjects[test_idx])

    result = {
        "seed": args.seed,
        "svm": {"C": 0.1, "gamma": 0.01},
        "feature_counts": {"engineered": int(engineered.shape[1]), "neural": int(neural.shape[1])},
        "alpha_definition": "fused=[standardized_engineered, alpha*standardized_neural]",
        "search_train_samples": int(len(search_idx)),
        "candidates": [{"alpha": alpha, "val": val} for alpha, val in candidates],
        "selected_alpha": best_alpha,
        "selected_val": best_val,
        "unconstrained_best_alpha": unconstrained_alpha,
        "unconstrained_best_val": unconstrained_val,
        "validation_gain_over_alpha_0": float(validation_gain),
        "selection_margin": args.selection_margin,
        "fallback_reason": fallback_reason,
        "test": test,
        "split_subjects": {
            name: values.astype(int).tolist()
            for name, values in zip(("train", "val", "test"), split_subjects)
        },
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    joblib.dump({
        "svm": final_svm,
        "engineered_scaler": engineered_scaler,
        "neural_scaler": neural_scaler,
        "alpha": best_alpha,
    }, os.path.join(args.output_dir, "hybrid_model.joblib"))
    print(f"UNCONSTRAINED alpha={unconstrained_alpha:g}, gain_over_alpha0={validation_gain:.6f}")
    print(f"SELECTED alpha={best_alpha:g}, fallback_reason={fallback_reason}")
    print("TEST", json.dumps(test, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
