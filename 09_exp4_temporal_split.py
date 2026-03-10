"""
Experiment 4: Temporal Split vs Random Split
Compare model performance under two splitting protocols
Diagnose temporal leakage / overestimation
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
TAMRHP      = _md.TAMRHP

DATASET_DIR = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\dataset"
OUT_DIR     = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\exp4"
CKPT_DIR    = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

N_TEMPORAL = 13
N_RATING   = 3
BATCH_SIZE = 512
EPOCHS     = 30
LR         = 1e-3

sample_text = np.load(os.path.join(DATASET_DIR, "random_train_text.npy"))
TEXT_DIM = sample_text.shape[1]
del sample_text

results = {}

# ── Random Split ──────────────────────────────────────────
print("[1/2] Training TAMRHP on Random Split ...")
rand_train = make_loader(DATASET_DIR, "random_train",   BATCH_SIZE, shuffle=True)
rand_val   = make_loader(DATASET_DIR, "random_val",     BATCH_SIZE)
rand_test  = make_loader(DATASET_DIR, "random_test",    BATCH_SIZE)

model_rand = TAMRHP(text_dim=TEXT_DIM, n_temporal=N_TEMPORAL, n_rating=N_RATING)
model_rand, hist_rand = train_model(
    model_rand, rand_train, rand_val, device,
    lr=LR, epochs=EPOCHS,
    save_path=os.path.join(CKPT_DIR, "tamrhp_random_exp4.pt"))

results["Random Split"] = evaluate(model_rand, rand_test, device)
print(f"  Random Split: {results['Random Split']}")

# ── Temporal Split ────────────────────────────────────────
print("[2/2] Training TAMRHP on Temporal Split ...")
temp_train = make_loader(DATASET_DIR, "temporal_train", BATCH_SIZE, shuffle=True)
temp_val   = make_loader(DATASET_DIR, "temporal_val",   BATCH_SIZE)
temp_test  = make_loader(DATASET_DIR, "temporal_test",  BATCH_SIZE)

model_temp = TAMRHP(text_dim=TEXT_DIM, n_temporal=N_TEMPORAL, n_rating=N_RATING)
model_temp, hist_temp = train_model(
    model_temp, temp_train, temp_val, device,
    lr=LR, epochs=EPOCHS,
    save_path=os.path.join(CKPT_DIR, "tamrhp_temporal_exp4.pt"))

results["Temporal Split"] = evaluate(model_temp, temp_test, device)
print(f"  Temporal Split: {results['Temporal Split']}")

# ── Overestimation Analysis ────────────────────────────────
r_mae = results["Random Split"]["MAE"]
t_mae = results["Temporal Split"]["MAE"]

if t_mae > 0:
    overestimation = (r_mae - t_mae) / t_mae * 100
    print(f"\nOverestimation analysis:")
    print(f"  Random MAE:   {r_mae:.4f}")
    print(f"  Temporal MAE: {t_mae:.4f}")
    print(f"  Overestimation = (Random - Temporal) / Temporal = {overestimation:+.1f}%")
    print(f"  (Negative means temporal split is harder, which is expected)")

# ── Results Table ─────────────────────────────────────────
print("\n" + "="*60)
print("EXPERIMENT 4 RESULTS: Temporal vs Random Split")
print("="*60)
df_res = pd.DataFrame(results).T.round(4)
df_res.index.name = "Protocol"
print(df_res.to_string())
df_res.to_csv(os.path.join(OUT_DIR, "exp4_results.csv"))

# ── Visualization ─────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 5))
metrics_list = ["MAE", "MSE", "Spearman", "NDCG@5"]
colors = ["#4C72B0", "#C44E52"]

for ax, metric in zip(axes, metrics_list):
    vals   = [results[s][metric] for s in results]
    labels = list(results.keys())
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.4)
    ax.set_title(metric, fontweight="bold")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    if metric in ["MAE","MSE"]:
        ax.set_ylabel("Lower is better ↓")
    else:
        ax.set_ylabel("Higher is better ↑")

plt.suptitle("Experiment 4: Temporal Split vs Random Split", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp4_split_comparison.png"), bbox_inches="tight")
plt.close()

# Training curves comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(hist_rand["train_loss"], label="Random Split", color="#4C72B0")
axes[0].plot(hist_temp["train_loss"], label="Temporal Split", color="#C44E52")
axes[0].set_title("Training Loss Comparison")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Huber Loss")
axes[0].legend()

axes[1].plot(hist_rand["val_mae"], label="Random Split Val MAE", color="#4C72B0")
axes[1].plot(hist_temp["val_mae"], label="Temporal Split Val MAE", color="#C44E52")
axes[1].set_title("Validation MAE Comparison")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MAE")
axes[1].legend()

plt.suptitle("Temporal vs Random Split: Training Dynamics", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp4_training_curves.png"), bbox_inches="tight")
plt.close()

# ── Prediction distribution comparison ───────────────────
_, preds_rand, labels_rand = evaluate(model_rand, rand_test, device, return_preds=True)
_, preds_temp, labels_temp = evaluate(model_temp, temp_test, device, return_preds=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(preds_rand, bins=50, alpha=0.6, label="Predictions", color="#4C72B0")
axes[0].hist(labels_rand, bins=50, alpha=0.6, label="Ground Truth", color="#DD8452")
axes[0].set_title("Random Split: Prediction Distribution")
axes[0].set_xlabel("log1p(useful)")
axes[0].legend()

axes[1].hist(preds_temp, bins=50, alpha=0.6, label="Predictions", color="#C44E52")
axes[1].hist(labels_temp, bins=50, alpha=0.6, label="Ground Truth", color="#DD8452")
axes[1].set_title("Temporal Split: Prediction Distribution")
axes[1].set_xlabel("log1p(useful)")
axes[1].legend()

plt.suptitle("Prediction vs Ground Truth Distributions", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp4_pred_dist.png"), bbox_inches="tight")
plt.close()

with open(os.path.join(OUT_DIR, "exp4_results.json"), "w") as f:
    json.dump({
        "results": results,
        "overestimation_pct": round(overestimation, 2) if t_mae > 0 else None
    }, f, indent=2)

print(f"\nExp4 complete. Results saved to {OUT_DIR}")
