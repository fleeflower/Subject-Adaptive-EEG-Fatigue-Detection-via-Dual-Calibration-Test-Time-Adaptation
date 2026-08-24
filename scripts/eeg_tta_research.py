"""Research-grade, label-free test-time output adaptation for cross-subject EEG.

The target labels are used only after adaptation to report metrics. Hyperparameters
are selected on validation subjects and then frozen before touching test subjects.

Implemented methods:
  - subject Otsu/GMM calibration
  - LAME-style Laplacian output adaptation (CVPR 2022)
  - AdaContrast-style target-neighbor probability refinement (CVPR 2022)
  - source-anchored, entropy-filtered T3A-style prototype adjustment (NeurIPS 2021)
"""

import argparse
import itertools
import json
import os

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

try:
    from scripts.compact_vigilance_baselines import load_data, split_by_subject
    from scripts.svm_vigilance_baseline import extract_features
except ImportError:
    from compact_vigilance_baselines import load_data, split_by_subject
    from svm_vigilance_baseline import extract_features


EPS = 1e-8


def sigmoid(score):
    score = np.clip(score, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-score))


def binary_probabilities(score):
    class_one = sigmoid(score)
    return np.column_stack([1.0 - class_one, class_one])


def report_metrics(labels, score, subjects, thresholds=None):
    predictions = np.zeros(len(labels), dtype=np.int64)
    if thresholds is None:
        predictions = (score >= 0.0).astype(np.int64)
    else:
        for subject in np.unique(subjects):
            mask = subjects == subject
            predictions[mask] = (score[mask] >= thresholds[int(subject)]).astype(np.int64)
    per_subject = {}
    for subject in np.unique(subjects):
        mask = subjects == subject
        per_subject[str(int(subject))] = {
            "accuracy": float(accuracy_score(labels[mask], predictions[mask])),
            "balanced_accuracy": float(balanced_accuracy_score(labels[mask], predictions[mask])),
            "f1": float(f1_score(labels[mask], predictions[mask], zero_division=0)),
            "roc_auc": float(roc_auc_score(labels[mask], score[mask])),
            "predicted_class_1_ratio": float(predictions[mask].mean()),
        }
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, score)),
        "macro_subject_f1": float(np.mean([value["f1"] for value in per_subject.values()])),
        "macro_subject_balanced_accuracy": float(np.mean([
            value["balanced_accuracy"] for value in per_subject.values()
        ])),
        "predicted_class_1_ratio": float(predictions.mean()),
        "all_same_class": bool(np.unique(predictions).size == 1),
        "per_subject": per_subject,
    }


def otsu_threshold(values, bins=128):
    histogram, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    left_weight = np.cumsum(histogram)
    right_weight = histogram.sum() - left_weight
    left_mean = np.cumsum(histogram * centers) / np.maximum(left_weight, 1)
    right_mean = (
        np.sum(histogram * centers) - np.cumsum(histogram * centers)
    ) / np.maximum(right_weight, 1)
    objective = left_weight * right_weight * (left_mean - right_mean) ** 2
    return float(centers[np.argmax(objective)])


def subject_thresholds(score, subjects, method):
    thresholds = {}
    for subject in np.unique(subjects):
        values = score[subjects == subject]
        if method == "otsu":
            threshold = otsu_threshold(values)
        elif method == "gmm":
            model = GaussianMixture(2, random_state=42, n_init=3).fit(values[:, None])
            threshold = float(np.sort(model.means_.ravel()).mean())
        elif method == "median":
            threshold = float(np.median(values))
        else:
            raise ValueError(method)
        thresholds[int(subject)] = threshold
    return thresholds


def lame_subject(score, features, bound_lambda=1.0, max_steps=100):
    """Official LAME fixed-point update with a normalized linear affinity."""
    probabilities = torch.as_tensor(binary_probabilities(score), dtype=torch.float32)
    unary = -torch.log(probabilities.clamp_min(1e-10))
    normalized = F.normalize(torch.as_tensor(features, dtype=torch.float32), p=2, dim=-1)
    kernel = normalized @ normalized.T
    kernel = 0.5 * (kernel + kernel.T)
    assignment = torch.softmax(-unary, dim=-1)
    old_energy = None
    for _ in range(max_steps):
        pairwise = bound_lambda * (kernel @ assignment)
        assignment = torch.softmax(-unary + pairwise, dim=-1)
        energy = torch.sum(
            unary * assignment
            - bound_lambda * pairwise * assignment
            + assignment * torch.log(assignment.clamp_min(1e-20))
        ).item()
        if old_energy is not None and abs(energy - old_energy) <= 1e-8 * max(abs(old_energy), 1.0):
            break
        old_energy = energy
    adapted = assignment.numpy()
    return np.log(adapted[:, 1] + EPS) - np.log(adapted[:, 0] + EPS)


def apply_lame(score, features, subjects, bound_lambda):
    output = np.empty_like(score)
    for subject in np.unique(subjects):
        mask = subjects == subject
        output[mask] = lame_subject(score[mask], features[mask], bound_lambda)
    return output


def neighbor_refinement(score, features, subjects, neighbors, blend):
    """AdaContrast-style soft voting in a per-subject target memory bank."""
    probabilities = binary_probabilities(score)
    output = np.empty_like(probabilities)
    for subject in np.unique(subjects):
        mask = subjects == subject
        local_features = features[mask]
        local_probabilities = probabilities[mask]
        count = min(neighbors + 1, len(local_features))
        indices = NearestNeighbors(n_neighbors=count).fit(local_features).kneighbors(
            local_features, return_distance=False
        )[:, 1:]
        voted = local_probabilities[indices].mean(axis=1)
        output[mask] = (1.0 - blend) * local_probabilities + blend * voted
    return np.log(output[:, 1] + EPS) - np.log(output[:, 0] + EPS)


def t3a_refinement(score, features, subjects, source_centroids, supports_per_class, blend):
    """Entropy-filtered target prototypes anchored by labeled source centroids."""
    normalized_features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), EPS)
    centroids = source_centroids / np.maximum(
        np.linalg.norm(source_centroids, axis=1, keepdims=True), EPS
    )
    output = np.empty_like(score)
    base_probabilities = binary_probabilities(score)
    entropy = -np.sum(base_probabilities * np.log(base_probabilities + EPS), axis=1)
    pseudo_labels = base_probabilities.argmax(axis=1)
    for subject in np.unique(subjects):
        mask = subjects == subject
        local_features = normalized_features[mask]
        local_entropy = entropy[mask]
        local_labels = pseudo_labels[mask]
        templates = []
        for class_index in (0, 1):
            candidates = np.flatnonzero(local_labels == class_index)
            if len(candidates):
                candidates = candidates[np.argsort(local_entropy[candidates])[:supports_per_class]]
                target_sum = local_features[candidates].sum(axis=0)
                source_weight = max(len(candidates), 1)
                template = source_weight * centroids[class_index] + target_sum
            else:
                template = centroids[class_index]
            template = template / max(np.linalg.norm(template), EPS)
            templates.append(template)
        prototype_score = local_features @ templates[1] - local_features @ templates[0]
        prototype_score *= np.std(score[mask]) / max(np.std(prototype_score), EPS)
        output[mask] = (1.0 - blend) * score[mask] + blend * prototype_score
    return output


def selection_key(metrics):
    return (
        metrics["macro_subject_balanced_accuracy"],
        metrics["macro_subject_f1"],
        metrics["roc_auc"],
    )


def tune(method, grid, adapt, validation):
    labels, score, features, subjects = validation
    candidates = []
    for parameters in grid:
        adapted_score = adapt(score, features, subjects, **parameters)
        result = report_metrics(labels, adapted_score, subjects)
        candidates.append({"parameters": parameters, "metrics": result})
        print(f"{method} {parameters} val_bal={result['balanced_accuracy']:.4f} "
              f"val_msbal={result['macro_subject_balanced_accuracy']:.4f} "
              f"val_f1={result['f1']:.4f} val_auc={result['roc_auc']:.4f}", flush=True)
    return max(candidates, key=lambda item: selection_key(item["metrics"])), candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="converted_vigilance_realistic")
    parser.add_argument("--model", default="baseline/results/hybrid_cnn_rbf/hybrid_model.joblib")
    parser.add_argument("--output_dir", default="baseline/results/eeg_tta_research")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw, labels, subjects, config = load_data(args.data_dir)
    (train_idx, val_idx, test_idx), split_subjects = split_by_subject(subjects, args.seed)
    engineered = extract_features(raw, config)
    bundle = joblib.load(args.model)
    standardized = bundle["engineered_scaler"].transform(engineered).astype(np.float32)
    classifier_input = np.concatenate([
        standardized,
        np.zeros((len(standardized), 32), dtype=np.float32),
    ], axis=1)
    base_score = bundle["svm"].decision_function(classifier_input)
    source_centroids = np.stack([
        standardized[train_idx][labels[train_idx] == class_index].mean(axis=0)
        for class_index in (0, 1)
    ])

    validation = (labels[val_idx], base_score[val_idx], standardized[val_idx], subjects[val_idx])
    test = (labels[test_idx], base_score[test_idx], standardized[test_idx], subjects[test_idx])
    results = {
        "protocol": "hyperparameters selected on validation subjects; target labels unused by adaptation",
        "split_subjects": {
            name: values.astype(int).tolist()
            for name, values in zip(("train", "val", "test"), split_subjects)
        },
        "methods": {},
    }

    results["methods"]["source"] = {
        "validation": report_metrics(validation[0], validation[1], validation[3]),
        "test": report_metrics(test[0], test[1], test[3]),
    }
    for method in ("median", "otsu", "gmm"):
        val_thresholds = subject_thresholds(validation[1], validation[3], method)
        test_thresholds = subject_thresholds(test[1], test[3], method)
        results["methods"][method] = {
            "validation": report_metrics(validation[0], validation[1], validation[3], val_thresholds),
            "test": report_metrics(test[0], test[1], test[3], test_thresholds),
        }

    best, candidates = tune(
        "lame",
        [{"bound_lambda": value} for value in (0.01, 0.03, 0.1, 0.3, 1.0)],
        apply_lame,
        validation,
    )
    adapted_test = apply_lame(test[1], test[2], test[3], **best["parameters"])
    results["methods"]["lame"] = {
        "selected": best,
        "candidates": candidates,
        "test": report_metrics(test[0], adapted_test, test[3]),
    }

    neighbor_grid = [
        {"neighbors": neighbors, "blend": blend}
        for neighbors, blend in itertools.product((5, 15, 50), (0.25, 0.5, 0.75))
    ]
    best, candidates = tune("neighbor", neighbor_grid, neighbor_refinement, validation)
    adapted_test = neighbor_refinement(test[1], test[2], test[3], **best["parameters"])
    results["methods"]["neighbor"] = {
        "selected": best,
        "candidates": candidates,
        "test": report_metrics(test[0], adapted_test, test[3]),
    }

    def apply_t3a(score, features, target_subjects, supports_per_class, blend):
        return t3a_refinement(
            score, features, target_subjects, source_centroids, supports_per_class, blend
        )

    t3a_grid = [
        {"supports_per_class": supports, "blend": blend}
        for supports, blend in itertools.product((10, 50, 100), (0.25, 0.5, 0.75))
    ]
    best, candidates = tune("t3a", t3a_grid, apply_t3a, validation)
    adapted_test = apply_t3a(test[1], test[2], test[3], **best["parameters"])
    results["methods"]["t3a"] = {
        "selected": best,
        "candidates": candidates,
        "test": report_metrics(test[0], adapted_test, test[3]),
    }

    # Conservative method fusion: graph refinement followed by label-free subject calibration.
    for threshold_method in ("otsu", "gmm"):
        thresholds = subject_thresholds(adapted_test, test[3], threshold_method)
        results["methods"][f"t3a_{threshold_method}"] = {
            "test": report_metrics(test[0], adapted_test, test[3], thresholds)
        }

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "results.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print("\nTEST SUMMARY")
    for method, record in results["methods"].items():
        metrics = record["test"]
        print(f"{method:14s} acc={metrics['accuracy']:.4f} bal={metrics['balanced_accuracy']:.4f} "
              f"f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f} "
              f"msf1={metrics['macro_subject_f1']:.4f} collapse={metrics['all_same_class']}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
