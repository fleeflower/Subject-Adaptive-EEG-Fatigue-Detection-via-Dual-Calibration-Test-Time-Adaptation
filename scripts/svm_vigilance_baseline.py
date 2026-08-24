"""Leakage-safe SVM baseline for the converted SEED-VIG dataset.

Input: [N, T, bands, H, W]. Only configured electrode positions are used.
Subject IDs are used exclusively for splitting and grouped evaluation.
"""

import argparse
import json
import os
import time

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC, SVC


def load_dataset(data_dir):
    features = np.load(os.path.join(data_dir, "eeg_features_vigilance.npy"), mmap_mode="r")
    labels = np.load(os.path.join(data_dir, "vigilance_labels.npy")).astype(np.int64)
    subjects = np.load(os.path.join(data_dir, "vigilance_subjects.npy")).astype(np.int64)
    with open(os.path.join(data_dir, "config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if features.ndim != 5:
        raise ValueError(f"Expected [N,T,bands,H,W], got {features.shape}")
    if len(features) != len(labels) or len(labels) != len(subjects):
        raise ValueError("Feature, label, and subject lengths do not match")
    return features, labels, subjects, config


def split_by_subject(subjects, seed=42, train_ratio=0.70, val_ratio=0.15):
    unique_subjects = np.unique(subjects).copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_subjects)
    n_train = int(len(unique_subjects) * train_ratio)
    n_val = int(len(unique_subjects) * val_ratio)
    train_subjects = unique_subjects[:n_train]
    val_subjects = unique_subjects[n_train:n_train + n_val]
    test_subjects = unique_subjects[n_train + n_val:]
    indices = tuple(
        np.flatnonzero(np.isin(subjects, split_subjects))
        for split_subjects in (train_subjects, val_subjects, test_subjects)
    )
    return indices, (train_subjects, val_subjects, test_subjects)


def extract_features(features, config, chunk_size=512):
    """Return temporal mean/std/end-to-start change at real electrode locations."""
    mapping = config.get("channel_mapping")
    if not mapping:
        raise ValueError("config.json does not contain channel_mapping")
    positions = [mapping[key] for key in sorted(mapping, key=lambda value: int(value))]
    rows = np.asarray([position[0] for position in positions], dtype=np.int64)
    cols = np.asarray([position[1] for position in positions], dtype=np.int64)
    if rows.max() >= features.shape[-2] or cols.max() >= features.shape[-1]:
        raise ValueError("channel_mapping contains coordinates outside the feature grid")

    output = []
    for start in range(0, len(features), chunk_size):
        batch = np.asarray(features[start:start + chunk_size], dtype=np.float32)
        electrodes = batch[:, :, :, rows, cols]  # [N, T, bands, electrodes]
        temporal_mean = electrodes.mean(axis=1)
        temporal_std = electrodes.std(axis=1)
        temporal_delta = electrodes[:, -1] - electrodes[:, 0]
        output.append(
            np.concatenate([temporal_mean, temporal_std, temporal_delta], axis=1)
            .reshape(len(batch), -1)
            .astype(np.float32)
        )
    engineered = np.concatenate(output, axis=0)
    if not np.isfinite(engineered).all():
        raise ValueError("Engineered features contain NaN or Inf")
    return engineered


def metrics(labels, predictions, scores, subjects):
    subject_f1 = []
    subject_accuracy = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        subject_f1.append(f1_score(labels[mask], predictions[mask], zero_division=0))
        subject_accuracy.append(accuracy_score(labels[mask], predictions[mask]))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "macro_subject_f1": float(np.mean(subject_f1)),
        "macro_subject_accuracy": float(np.mean(subject_accuracy)),
        "predicted_class_1_ratio": float(np.mean(predictions == 1)),
    }


def parameter_grid(model_name):
    if model_name == "linear":
        return [{"C": value} for value in (0.001, 0.01, 0.1, 1.0, 10.0)]
    return [
        {"C": c_value, "gamma": gamma}
        for c_value in (0.1, 1.0, 10.0, 100.0)
        for gamma in ("scale", 0.001, 0.01)
    ]


def build_model(model_name, parameters):
    if model_name == "linear":
        classifier = LinearSVC(
            C=parameters["C"], class_weight="balanced", dual="auto", max_iter=20000
        )
    else:
        classifier = SVC(
            C=parameters["C"], gamma=parameters["gamma"], kernel="rbf",
            class_weight="balanced", cache_size=4096,
        )
    return Pipeline([("scale", StandardScaler()), ("svm", classifier)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="converted_vigilance_realistic")
    parser.add_argument("--model", choices=("linear", "rbf"), default="linear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="baseline/results/svm_vigilance")
    parser.add_argument(
        "--rbf_search_samples", type=int, default=5000,
        help="Stratified training subset used only for RBF hyperparameter search; 0 uses all training samples",
    )
    args = parser.parse_args()

    raw, labels, subjects, config = load_dataset(args.data_dir)
    features = extract_features(raw, config)
    (train_idx, val_idx, test_idx), split_subjects = split_by_subject(subjects, seed=args.seed)
    print(f"Engineered features: {features.shape}")
    for name, idx, split_ids in zip(("train", "val", "test"),
                                    (train_idx, val_idx, test_idx), split_subjects):
        print(f"{name}: n={len(idx)}, subjects={split_ids.tolist()}, labels={np.bincount(labels[idx], minlength=2).tolist()}")

    search_train_idx = train_idx
    if args.model == "rbf" and 0 < args.rbf_search_samples < len(train_idx):
        strata = np.char.add(
            np.char.add(subjects[train_idx].astype(str), "_"),
            labels[train_idx].astype(str),
        )
        search_train_idx, _ = train_test_split(
            train_idx,
            train_size=args.rbf_search_samples,
            random_state=args.seed,
            stratify=strata,
        )
        print(f"RBF search uses {len(search_train_idx)} subject/label-stratified training samples")

    search_results = []
    best_model = None
    best_parameters = None
    best_selection_score = -np.inf
    for parameters in parameter_grid(args.model):
        started = time.perf_counter()
        model = build_model(args.model, parameters)
        model.fit(features[search_train_idx], labels[search_train_idx])
        val_predictions = model.predict(features[val_idx])
        val_scores = model.decision_function(features[val_idx])
        val_metrics = metrics(labels[val_idx], val_predictions, val_scores, subjects[val_idx])
        elapsed = time.perf_counter() - started
        record = {"parameters": parameters, "val": val_metrics, "fit_seconds": elapsed}
        search_results.append(record)
        print(f"params={parameters} val_macro_subject_f1={val_metrics['macro_subject_f1']:.4f} "
              f"val_acc={val_metrics['accuracy']:.4f} val_auc={val_metrics['roc_auc']:.4f} time={elapsed:.1f}s",
              flush=True)
        selection_score = val_metrics["macro_subject_f1"]
        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_parameters = parameters
            best_model = model

    # Refit once on train+validation after hyperparameter selection, then touch test once.
    train_val_idx = np.concatenate([train_idx, val_idx])
    best_model = build_model(args.model, best_parameters)
    best_model.fit(features[train_val_idx], labels[train_val_idx])
    test_predictions = best_model.predict(features[test_idx])
    test_scores = best_model.decision_function(features[test_idx])
    test_metrics = metrics(labels[test_idx], test_predictions, test_scores, subjects[test_idx])

    result = {
        "seed": args.seed,
        "model": args.model,
        "feature_definition": "electrode-wise temporal mean, std, and last-minus-first",
        "feature_count": int(features.shape[1]),
        "hyperparameter_search_train_samples": int(len(search_train_idx)),
        "selection_metric": "validation macro_subject_f1",
        "best_parameters": best_parameters,
        "search": search_results,
        "test": test_metrics,
        "split_subjects": {
            name: ids.astype(int).tolist()
            for name, ids in zip(("train", "val", "test"), split_subjects)
        },
    }
    os.makedirs(args.output_dir, exist_ok=True)
    result_path = os.path.join(args.output_dir, f"{args.model}_results.json")
    model_path = os.path.join(args.output_dir, f"{args.model}_model.joblib")
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    joblib.dump(best_model, model_path)
    print(f"Best parameters: {best_parameters}")
    print("Test:", json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(f"Saved results to {result_path}")
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
