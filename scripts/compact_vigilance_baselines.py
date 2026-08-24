"""Compact progressive neural baselines for converted SEED-VIG features.

Variants add one inductive bias at a time:
  temporal_lstm: raw 16-step electrode/band sequence -> LSTM
  spatial_cnn_lstm: per-frame 2D CNN -> LSTM
  freq_spatial_lstm: frequency Conv1d -> spatial Conv2d -> LSTM

Subject IDs are never model inputs. They are only used for subject-wise splits
and grouped evaluation.
"""

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset


VARIANTS = ("temporal_lstm", "spatial_cnn_lstm", "freq_spatial_lstm")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(data_dir):
    features = np.load(os.path.join(data_dir, "eeg_features_vigilance.npy"), mmap_mode="r")
    labels = np.load(os.path.join(data_dir, "vigilance_labels.npy")).astype(np.int64)
    subjects = np.load(os.path.join(data_dir, "vigilance_subjects.npy")).astype(np.int64)
    with open(os.path.join(data_dir, "config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if features.ndim != 5:
        raise ValueError(f"Expected [N,T,bands,H,W], got {features.shape}")
    return features, labels, subjects, config


def split_by_subject(subjects, seed=42, train_ratio=0.70, val_ratio=0.15):
    unique_subjects = np.unique(subjects).copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_subjects)
    n_train = int(len(unique_subjects) * train_ratio)
    n_val = int(len(unique_subjects) * val_ratio)
    split_subjects = (
        unique_subjects[:n_train],
        unique_subjects[n_train:n_train + n_val],
        unique_subjects[n_train + n_val:],
    )
    indices = tuple(
        np.flatnonzero(np.isin(subjects, subject_group))
        for subject_group in split_subjects
    )
    return indices, split_subjects


def electrode_coordinates(config):
    mapping = config.get("channel_mapping")
    if not mapping:
        raise ValueError("config.json does not contain channel_mapping")
    positions = [mapping[key] for key in sorted(mapping, key=lambda value: int(value))]
    rows = np.asarray([position[0] for position in positions], dtype=np.int64)
    cols = np.asarray([position[1] for position in positions], dtype=np.int64)
    return rows, cols


class VigilanceDataset(Dataset):
    def __init__(self, features, labels, subjects, indices):
        self.features = features
        self.labels = labels
        self.subjects = subjects
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        # Copy one memory-mapped sample into writable contiguous memory.
        feature = torch.from_numpy(np.array(self.features[index], dtype=np.float32, copy=True))
        return feature, int(self.labels[index]), int(self.subjects[index])


class TemporalLSTM(nn.Module):
    def __init__(self, bands, rows, cols, hidden_size=32, dropout=0.2):
        super().__init__()
        self.register_buffer("rows", torch.as_tensor(rows, dtype=torch.long))
        self.register_buffer("cols", torch.as_tensor(cols, dtype=torch.long))
        input_size = bands * len(rows)
        self.input_norm = nn.LayerNorm(input_size)
        self.temporal = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x):
        x = x[:, :, :, self.rows, self.cols]  # [B,T,bands,electrodes]
        x = x.flatten(2)
        x = self.input_norm(x)
        x, _ = self.temporal(x)
        return self.classifier(x.mean(dim=1)).squeeze(1)


class SpatialEncoder(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.output_size = 16 * 2 * 2

    def forward(self, x):
        return self.network(x).flatten(1)


class SpatialCNNLSTM(nn.Module):
    def __init__(self, bands, height, width, rows, cols, hidden_size=32, dropout=0.2):
        super().__init__()
        mask = torch.zeros(1, 1, 1, height, width)
        mask[:, :, :, rows, cols] = 1.0
        self.register_buffer("electrode_mask", mask)
        self.spatial = SpatialEncoder(bands)
        self.temporal = nn.LSTM(self.spatial.output_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x):
        batch, steps, bands, height, width = x.shape
        x = x * self.electrode_mask
        x = self.spatial(x.reshape(batch * steps, bands, height, width))
        x = x.reshape(batch, steps, -1)
        x, _ = self.temporal(x)
        return self.classifier(x.mean(dim=1)).squeeze(1)


class FrequencySpatialLSTM(nn.Module):
    def __init__(self, bands, height, width, rows, cols, hidden_size=32, dropout=0.2):
        super().__init__()
        mask = torch.zeros(1, 1, 1, height, width)
        mask[:, :, :, rows, cols] = 1.0
        self.register_buffer("electrode_mask", mask)
        self.frequency = nn.Sequential(
            nn.Conv1d(1, 4, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Keep all five ordered band positions: 4 filters x 5 bands.
        self.spatial = SpatialEncoder(4 * bands)
        self.temporal = nn.LSTM(self.spatial.output_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward_features(self, x):
        batch, steps, bands, height, width = x.shape
        x = x * self.electrode_mask
        x = x.permute(0, 1, 3, 4, 2).reshape(-1, 1, bands)
        x = self.frequency(x)
        x = x.reshape(batch * steps, height, width, 4 * bands).permute(0, 3, 1, 2)
        spatial_mask = self.electrode_mask.reshape(1, 1, height, width)
        x = self.spatial(x * spatial_mask)
        x = x.reshape(batch, steps, -1)
        x, _ = self.temporal(x)
        return x.mean(dim=1)

    def forward(self, x):
        return self.classifier(self.forward_features(x)).squeeze(1)


def build_model(variant, shape, rows, cols, hidden_size, dropout):
    _, steps, bands, height, width = shape
    del steps
    if variant == "temporal_lstm":
        return TemporalLSTM(bands, rows, cols, hidden_size, dropout)
    if variant == "spatial_cnn_lstm":
        return SpatialCNNLSTM(bands, height, width, rows, cols, hidden_size, dropout)
    return FrequencySpatialLSTM(bands, height, width, rows, cols, hidden_size, dropout)


def compute_metrics(labels, probabilities, subjects):
    predictions = probabilities >= 0.5
    per_subject = {}
    for subject in np.unique(subjects):
        mask = subjects == subject
        per_subject[str(int(subject))] = {
            "accuracy": float(accuracy_score(labels[mask], predictions[mask])),
            "balanced_accuracy": float(balanced_accuracy_score(labels[mask], predictions[mask])),
            "f1": float(f1_score(labels[mask], predictions[mask], zero_division=0)),
            "roc_auc": float(roc_auc_score(labels[mask], probabilities[mask])),
            "predicted_class_1_ratio": float(predictions[mask].mean()),
        }
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "macro_subject_f1": float(np.mean([value["f1"] for value in per_subject.values()])),
        "macro_subject_balanced_accuracy": float(np.mean([
            value["balanced_accuracy"] for value in per_subject.values()
        ])),
        "predicted_class_1_ratio": float(predictions.mean()),
        "per_subject": per_subject,
    }


def train_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    loss_sum = 0.0
    correct = 0
    count = 0
    for features, labels, _ in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.float32, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            logits = model(features)
            loss = criterion(logits, labels)
        if scaler is None:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        loss_sum += loss.item() * len(labels)
        correct += ((logits.detach() >= 0) == (labels >= 0.5)).sum().item()
        count += len(labels)
    return loss_sum / count, correct / count


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses = 0.0
    probabilities = []
    labels_all = []
    subjects_all = []
    for features, labels, subjects in loader:
        features = features.to(device, non_blocking=True)
        labels_device = labels.to(device, dtype=torch.float32, non_blocking=True)
        logits = model(features)
        losses += criterion(logits, labels_device).item() * len(labels)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(labels.numpy())
        subjects_all.append(subjects.numpy())
    probabilities = np.concatenate(probabilities)
    labels_all = np.concatenate(labels_all)
    subjects_all = np.concatenate(subjects_all)
    result = compute_metrics(labels_all, probabilities, subjects_all)
    result["loss"] = float(losses / len(labels_all))
    return result


def make_loaders(features, labels, subjects, split_indices, batch_size, workers, seed):
    train_idx, val_idx, test_idx = split_indices
    datasets = [
        VigilanceDataset(features, labels, subjects, indices)
        for indices in (train_idx, val_idx, test_idx)
    ]
    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(datasets[0], shuffle=True, generator=generator, **common)
    val_loader = DataLoader(datasets[1], shuffle=False, **common)
    test_loader = DataLoader(datasets[2], shuffle=False, **common)
    return train_loader, val_loader, test_loader


def run_training(variant, lr, args, data, split_indices, rows, cols, device):
    features, labels, subjects = data
    set_seed(args.seed)
    loaders = make_loaders(
        features, labels, subjects, split_indices, args.batch_size, args.workers, args.seed
    )
    train_loader, val_loader, test_loader = loaders
    model = build_model(variant, features.shape, rows, cols, args.hidden_size, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" and args.amp else None
    best_state = None
    best_val = None
    best_epoch = -1
    stale_epochs = 0
    history = []
    started = time.perf_counter()

    for epoch in range(args.epochs):
        train_loss, train_accuracy = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        val = evaluate(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val": val,
        })
        print(
            f"{variant} lr={lr:g} epoch={epoch + 1:02d} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} "
            f"val_auc={val['roc_auc']:.4f} val_msbal={val['macro_subject_balanced_accuracy']:.4f} "
            f"val_msf1={val['macro_subject_f1']:.4f}",
            flush=True,
        )
        score = (
            val["macro_subject_balanced_accuracy"],
            val["macro_subject_f1"],
            val["roc_auc"],
        )
        best_score = (-np.inf, -np.inf, -np.inf) if best_val is None else (
            best_val["macro_subject_balanced_accuracy"],
            best_val["macro_subject_f1"],
            best_val["roc_auc"],
        )
        if score > best_score:
            best_state = copy.deepcopy(model.state_dict())
            best_val = val
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, criterion, device)
    return {
        "variant": variant,
        "lr": lr,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "best_epoch": best_epoch,
        "best_val": best_val,
        "test": test,
        "history": history,
        "elapsed_seconds": float(time.perf_counter() - started),
        "state_dict": best_state,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="converted_vigilance_realistic")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--learning_rates", default="0.001,0.0003")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--output_dir", default="baseline/results/compact_vigilance")
    args = parser.parse_args()

    variants = [value.strip() for value in args.variants.split(",") if value.strip()]
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}")
    learning_rates = [float(value) for value in args.learning_rates.split(",")]
    features, labels, subjects, config = load_data(args.data_dir)
    split_indices, split_subjects = split_by_subject(subjects, args.seed)
    rows, cols = electrode_coordinates(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, data={features.shape}, electrodes={len(rows)}")
    for name, indices, ids in zip(("train", "val", "test"), split_indices, split_subjects):
        print(f"{name}: n={len(indices)}, subjects={ids.tolist()}, "
              f"labels={np.bincount(labels[indices], minlength=2).tolist()}")

    os.makedirs(args.output_dir, exist_ok=True)
    summary = {
        "seed": args.seed,
        "split_subjects": {
            name: ids.astype(int).tolist()
            for name, ids in zip(("train", "val", "test"), split_subjects)
        },
        "selection_metric": "validation macro_subject_balanced_accuracy, then macro_subject_f1 and roc_auc",
        "variants": {},
    }
    data = (features, labels, subjects)
    for variant in variants:
        candidates = []
        for lr in learning_rates:
            result = run_training(
                variant, lr, args, data, split_indices, rows, cols, device
            )
            state_dict = result.pop("state_dict")
            candidates.append((result, state_dict))
        best_result, best_state = max(
            candidates,
            key=lambda item: (
                item[0]["best_val"]["macro_subject_balanced_accuracy"],
                item[0]["best_val"]["macro_subject_f1"],
                item[0]["best_val"]["roc_auc"],
            ),
        )
        summary["variants"][variant] = {
            "selected": best_result,
            "learning_rate_search": [item[0] for item in candidates],
        }
        checkpoint_path = os.path.join(args.output_dir, f"{variant}_best.pt")
        torch.save({
            "variant": variant,
            "state_dict": best_state,
            "model_config": {
                "hidden_size": args.hidden_size,
                "dropout": args.dropout,
                "learning_rate": best_result["lr"],
            },
            "split_subjects": summary["split_subjects"],
            "best_val": best_result["best_val"],
            "test": best_result["test"],
        }, checkpoint_path)
        print(f"SELECTED {variant}: lr={best_result['lr']:g}, epoch={best_result['best_epoch']}, "
              f"params={best_result['parameter_count']}, test={best_result['test']}", flush=True)

    result_path = os.path.join(args.output_dir, "results.json")
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"Saved results to {result_path}")


if __name__ == "__main__":
    main()
