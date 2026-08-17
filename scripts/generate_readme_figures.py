"""Génère les figures README (métriques par classe + scores de drift)."""
from pathlib import Path

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/tmp/readme_images")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

with open("/app/artifacts/evaluation/evaluation_report.json", encoding="utf-8") as handle:
    evaluation = json.load(handle)

report = evaluation["classification_report"]
precision = [report[name]["precision"] for name in CLASSES]
recall = [report[name]["recall"] for name in CLASSES]
f1 = [report[name]["f1-score"] for name in CLASSES]

x = np.arange(len(CLASSES))
width = 0.27
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - width, precision, width, label="Precision", color="#1f77b4")
ax.bar(x, recall, width, label="Recall", color="#ff7f0e")
ax.bar(x + width, f1, width, label="F1-score", color="#2ca02c")
ax.axhline(0.75, color="#d62728", linestyle="--", linewidth=1, label="Seuil OS-01 (0.75)")
ax.set_xticks(x)
ax.set_xticklabels(CLASSES, rotation=25, ha="right")
ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Score")
ax.set_title("Métriques par classe — jeu de test CIFAR-10 (n = 9 000)")
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "per_class_metrics.png", dpi=140)
plt.close(fig)

with open("/app/reports/drift_report.json", encoding="utf-8") as handle:
    drift = json.load(handle)

table = next(m for m in drift["metrics"] if m["metric"] == "DataDriftTable")
by_col = table["result"]["drift_by_columns"]
names = list(by_col.keys())
scores = [by_col[n]["drift_score"] for n in names]
detected = [by_col[n]["drift_detected"] for n in names]
colors = ["#d62728" if flag else "#2ca02c" for flag in detected]

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(names, scores, color=colors)
ax.axhline(0.1, color="#333333", linestyle="--", linewidth=1, label="Seuil Wasserstein (0.10)")
ax.set_ylabel("Score de drift (Wasserstein normalisé)")
ax.set_title("Data drift Evidently — référence train vs production simulée")
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=25, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "drift_scores.png", dpi=140)
plt.close(fig)

print("OK", list(OUT.iterdir()))
