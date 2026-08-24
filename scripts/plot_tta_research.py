"""Plot the TTA ablation and multi-split robustness summary."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULT_DIR = "baseline/results/eeg_tta_research"


with open(os.path.join(RESULT_DIR, "results.json"), encoding="utf-8") as handle:
    ablation = json.load(handle)
with open(os.path.join(RESULT_DIR, "multiseed_results.json"), encoding="utf-8") as handle:
    multiseed = json.load(handle)

methods = ["source", "otsu", "lame", "neighbor", "t3a", "t3a_otsu"]
labels = ["Source", "Otsu", "LAME", "Neighbor", "T3A", "T3A+Otsu"]
colors = ["#6B7280", "#60A5FA", "#F87171", "#FBBF24", "#34D399", "#2563EB"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

x = np.arange(len(methods))
width = 0.25
for offset, key, name in [(-width, "accuracy", "Accuracy"),
                          (0, "balanced_accuracy", "Balanced Acc"),
                          (width, "f1", "F1")]:
    values = [ablation["methods"][method]["test"][key] for method in methods]
    axes[0].bar(x + offset, values, width, label=name)
axes[0].set_xticks(x, labels, rotation=25, ha="right")
axes[0].set_ylim(0, 0.82)
axes[0].set_ylabel("Score")
axes[0].set_title("Seed=42 TTA Ablation")
axes[0].legend(frameon=False)
axes[0].grid(axis="y", alpha=0.2)

multi_methods = ["source", "t3a", "t3a_otsu"]
multi_labels = ["Source", "T3A", "T3A+Otsu"]
x2 = np.arange(len(multi_methods))
for offset, key, name in [(-width, "accuracy", "Accuracy"),
                          (0, "balanced_accuracy", "Balanced Acc"),
                          (width, "f1", "F1")]:
    means = [multiseed["summary"][method][key]["mean"] for method in multi_methods]
    stds = [multiseed["summary"][method][key]["std"] for method in multi_methods]
    axes[1].bar(x2 + offset, means, width, yerr=stds, capsize=4, label=name)
axes[1].set_xticks(x2, multi_labels)
axes[1].set_ylim(0, 0.82)
axes[1].set_ylabel("Mean score across 3 subject splits")
axes[1].set_title("Multi-split Robustness (mean ± std)")
axes[1].legend(frameon=False)
axes[1].grid(axis="y", alpha=0.2)

fig.suptitle("Conservative Test-Time Adaptation for Cross-Subject EEG Vigilance", fontsize=14)
fig.tight_layout()
output = os.path.join(RESULT_DIR, "tta_research_summary.png")
fig.savefig(output, dpi=180, bbox_inches="tight")
print(output)
