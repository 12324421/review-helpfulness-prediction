"""
Experiment 2: Modality Ablation Study
Models: T-only, T+R, T+P, R+P, T+R+P (Ours)
Quantify each modality's contribution
"""
import numpy as np
import pandas as pd
import os, json, torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import sys, importlib.util

def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(
        modname, os.path.join(os.path.dirname(__file__), fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod

_tu = _load("05_train_utils.py", "train_utils")
_md = _load("04_models.py",      "models")

make_loader = _tu.make_loader
train_model = _tu.train_model
evaluate    = _tu.evaluate

TextOnly      = _md.TextOnly
TextRating    = _md.TextRating
TextTemporal  = _md.TextTemporal
RatingTemporal = _md.RatingTemporal
TAMRHP        = _md.TAMRHP

DATASET_DIR = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\dataset"
OUT_DIR     = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\exp2"
CKPT_DIR    = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

BATCH_SIZE = 512
EPOCHS     = 30
LR         = 1e-3
N_TEMPORAL = 13
N_RATING   = 3

train_loader = make_loader(DATASET_DIR, "random_train", BATCH_SIZE, shuffle=True)
val_loader   = make_loader(DATASET_DIR, "random_val",   BATCH_SIZE)
test_loader  = make_loader(DATASET_DIR, "random_test",  BATCH_SIZE)

sample_text, _, _ = next(iter(train_loader))
TEXT_DIM = sample_text.shape[1]

ablation_configs = {
    "T-only":    TextOnly(text_dim=TEXT_DIM),
    "T+R":       TextRating(text_dim=TEXT_DIM, n_rating=N_RATING),
    "T+P":       TextTemporal(text_dim=TEXT_DIM, n_temporal=N_TEMPORAL),
    "R+P":       RatingTemporal(n_rating=N_RATING, n_temporal=N_TEMPORAL),
    "T+R+P (Ours)": TAMRHP(text_dim=TEXT_DIM, n_temporal=N_TEMPORAL, n_rating=N_RATING),
}

results = {}
for name, model in ablation_configs.items():
    print(f"\nTraining [{name}] ...")
    ckpt = os.path.join(CKPT_DIR, f"ablation_{name.replace('+','_').replace(' ','')}.pt")
    model, _ = train_model(model, train_loader, val_loader, device,
                           lr=LR, epochs=EPOCHS, save_path=ckpt)
    metrics = evaluate(model, test_loader, device)
    results[name] = metrics
    print(f"  {name}: {metrics}")

# ── Results Table ─────────────────────────────────────────
print("\n" + "="*60)
print("EXPERIMENT 2 RESULTS: Modality Ablation")
print("="*60)
df_res = pd.DataFrame(results).T.round(4)
df_res.index.name = "Variant"
print(df_res.to_string())
df_res.to_csv(os.path.join(OUT_DIR, "exp2_results.csv"))

# Compute marginal gain of temporal
if "T+R" in results and "T+R+P (Ours)" in results:
    delta_mae = results["T+R"]["MAE"] - results["T+R+P (Ours)"]["MAE"]
    delta_spearman = results["T+R+P (Ours)"]["Spearman"] - results["T+R"]["Spearman"]
    print(f"\nMarginal gain of temporal features (T+R → T+R+P):")
    print(f"  ΔMAE = {delta_mae:+.4f} (positive = improvement)")
    print(f"  ΔSpearman = {delta_spearman:+.4f}")

# ── Visualization ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
metrics_list = ["MAE", "MSE", "Spearman", "NDCG@5"]
colors = ["#4C72B0","#55A868","#DD8452","#C44E52","#8172B2"]

for ax, metric in zip(axes.flat, metrics_list):
    vals   = [results[m][metric] for m in results]
    models = list(results.keys())
    bars = ax.bar(models, vals, color=colors[:len(models)], edgecolor="white")
    ax.set_title(metric, fontsize=12, fontweight="bold")
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    if metric in ["MAE","MSE"]:
        ax.set_ylabel("Lower is better ↓")
    else:
        ax.set_ylabel("Higher is better ↑")

plt.suptitle("Experiment 2: Modality Ablation Study", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp2_ablation_bar.png"), bbox_inches="tight")
plt.close()

# Radar chart
from matplotlib.patches import FancyArrowPatch
categories = list(results.keys())
metrics_radar = ["MAE", "Spearman", "NDCG@5"]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(metrics_radar))
width = 0.15
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metrics_radar]
    ax.bar(x + i * width, vals, width, label=name, color=colors[i])

ax.set_xticks(x + width * 2)
ax.set_xticklabels(metrics_radar)
ax.legend(fontsize=8, loc="upper right")
ax.set_title("Modality Ablation: Key Metrics Comparison")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp2_grouped_bar.png"), bbox_inches="tight")
plt.close()

with open(os.path.join(OUT_DIR, "exp2_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"\nExp2 complete. Results saved to {OUT_DIR}")
