"""Multi-split robustness check for source-anchored T3A plus subject Otsu."""

import argparse
import json
import os

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from scripts.compact_vigilance_baselines import load_data, split_by_subject
    from scripts.eeg_tta_research import (
        report_metrics,
        subject_thresholds,
        t3a_refinement,
    )
    from scripts.svm_vigilance_baseline import extract_features
except ImportError:
    from compact_vigilance_baselines import load_data, split_by_subject
    from eeg_tta_research import report_metrics, subject_thresholds, t3a_refinement
    from svm_vigilance_baseline import extract_features


def summarize(records, method):
    keys = ("accuracy", "balanced_accuracy", "f1", "roc_auc", "macro_subject_f1")
    return {
        key: {
            "mean": float(np.mean([record[method][key] for record in records])),
            "std": float(np.std([record[method][key] for record in records])),
        }
        for key in keys
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="converted_vigilance_realistic")
    parser.add_argument("--seeds", default="7,42,2025")
    parser.add_argument("--output_dir", default="baseline/results/eeg_tta_research")
    args = parser.parse_args()

    raw, labels, subjects, config = load_data(args.data_dir)
    engineered = extract_features(raw, config)
    records = []
    for seed in [int(value) for value in args.seeds.split(",")]:
        (train_idx, _, test_idx), split_subjects = split_by_subject(subjects, seed)
        scaler = StandardScaler().fit(engineered[train_idx])
        features = scaler.transform(engineered).astype(np.float32)
        classifier = SVC(
            C=0.1, gamma=0.01, kernel="rbf", class_weight="balanced", cache_size=4096
        )
        classifier.fit(features[train_idx], labels[train_idx])
        source_score = classifier.decision_function(features[test_idx])
        source_centroids = np.stack([
            features[train_idx][labels[train_idx] == class_index].mean(axis=0)
            for class_index in (0, 1)
        ])
        adapted_score = t3a_refinement(
            source_score,
            features[test_idx],
            subjects[test_idx],
            source_centroids,
            supports_per_class=100,
            blend=0.75,
        )
        source = report_metrics(labels[test_idx], source_score, subjects[test_idx])
        adapted = report_metrics(labels[test_idx], adapted_score, subjects[test_idx])
        thresholds = subject_thresholds(adapted_score, subjects[test_idx], "otsu")
        adapted_otsu = report_metrics(
            labels[test_idx], adapted_score, subjects[test_idx], thresholds
        )
        record = {
            "seed": seed,
            "test_subjects": split_subjects[2].astype(int).tolist(),
            "source": source,
            "t3a": adapted,
            "t3a_otsu": adapted_otsu,
        }
        records.append(record)
        print(
            f"seed={seed} subjects={record['test_subjects']} "
            f"source_acc={source['accuracy']:.4f} source_bal={source['balanced_accuracy']:.4f} "
            f"adapt_acc={adapted_otsu['accuracy']:.4f} adapt_bal={adapted_otsu['balanced_accuracy']:.4f} "
            f"adapt_f1={adapted_otsu['f1']:.4f}",
            flush=True,
        )

    result = {
        "fixed_hyperparameters": {
            "svm_C": 0.1,
            "svm_gamma": 0.01,
            "t3a_supports_per_class": 100,
            "t3a_blend": 0.75,
            "threshold": "subject Otsu",
        },
        "records": records,
        "summary": {
            method: summarize(records, method)
            for method in ("source", "t3a", "t3a_otsu")
        },
    }
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "multiseed_results.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
