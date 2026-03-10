"""
Experiment 1: SOTA Benchmarking
Models: D-CNN, Bi-LSTM, DMAF, XGBoost, TAMRHP (ours)
Split: Random Split
Metrics: MAE, MSE, Spearman, NDCG@5
"""
import numpy as np
import pandas as pd
import os, json, torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import sys, os, importlib.util

def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(
        modname, os.path.join(os.path.dirname(__file__), fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod

_tu = _load("05_train_utils.py", "train_utils")
_md = _load("04_models.py",      "models")

make_loader  = _tu.make_loader
train_model  = _tu.train_model
evaluate     = _tu.evaluate
ndcg_at_k    = _tu.ndcg_at_k

DCNN            = _md.DCNN
BiLSTMModel     = _md.BiLSTMModel
DMAF            = _md.DMAF
TAMRHP          = _md.TAMRHP
get_xgboost_model = _md.get_xgboost_model

DATASET_DIR = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\dataset"
OUT_DIR     = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\exp1"
CKPT_DIR    = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

BATCH_SIZE = 512
EPOCHS     = 30
LR         = 1e-3

# ── Load data ─────────────────────────────────────────────
print("Loading dataset ...")
train_loader = make_loader(DATASET_DIR, "random_train", BATCH_SIZE, shuffle=True)
val_loader   = make_loader(DATASET_DIR, "random_val",   BATCH_SIZE)
test_loader  = make_loader(DATASET_DIR, "random_test",  BATCH_SIZE)

# Quick check dims
sample_text, sample_struct, _ = next(iter(train_loader))
TEXT_DIM   = sample_text.shape[1]
STRUCT_DIM = sample_struct.shape[1]
N_TEMPORAL = 13
N_RATING   = 3
print(f"text_dim={TEXT_DIM}, struct_dim={STRUCT_DIM}")

results = {}

# ── 1. XGBoost ────────────────────────────────────────────
print("\n[1/5] Training XGBoost ...")
X_train = np.concatenate([
    np.load(os.path.join(DATASET_DIR, "random_train_text.npy")),
    np.load(os.path.join(DATASET_DIR, "random_train_struct.npy"))
], axis=1)
y_train = np.load(os.path.join(DATASET_DIR, "random_train_label.npy"))
X_test  = np.concatenate([
    np.load(os.path.join(DATASET_DIR, "random_test_text.npy")),
    np.load(os.path.join(DATASET_DIR, "random_test_struct.npy"))
], axis=1)
y_test  = np.load(os.path.join(DATASET_DIR, "random_test_label.npy"))

xgb = get_xgboost_model()
xgb.fit(X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50)
xgb_preds = xgb.predict(X_test)

from scipy.stats import spearmanr
xgb_mae  = float(np.mean(np.abs(xgb_preds - y_test)))
xgb_mse  = float(np.mean((xgb_preds - y_test) ** 2))
xgb_corr, _ = spearmanr(xgb_preds, y_test)
xgb_ndcg = ndcg_at_k(y_test, xgb_preds, k=5)
results["XGBoost (T+R)"] = {"MAE": xgb_mae, "MSE": xgb_mse,
                              "Spearman": xgb_corr, "NDCG@5": xgb_ndcg}
print(f"  XGBoost: MAE={xgb_mae:.4f}, MSE={xgb_mse:.4f}, "
      f"Spearman={xgb_corr:.4f}, NDCG@5={xgb_ndcg:.4f}")

# Free memory
del X_train, X_test

# ── 2. D-CNN ──────────────────────────────────────────────
print("\n[2/5] Training D-CNN ...")
dcnn = DCNN(text_dim=TEXT_DIM)
dcnn, _ = train_model(dcnn, train_loader, val_loader, device,
                      lr=LR, epochs=EPOCHS,
                      save_path=os.path.join(CKPT_DIR, "dcnn.pt"))
results["D-CNN"] = evaluate(dcnn, test_loader, device)
print(f"  D-CNN: {results['D-CNN']}")

# ── 3. Bi-LSTM ────────────────────────────────────────────
print("\n[3/5] Training Bi-LSTM ...")
bilstm = BiLSTMModel()
bilstm, _ = train_model(bilstm, train_loader, val_loader, device,
                        lr=LR, epochs=EPOCHS,
                        save_path=os.path.join(CKPT_DIR, "bilstm.pt"))
results["Bi-LSTM"] = evaluate(bilstm, test_loader, device)
print(f"  Bi-LSTM: {results['Bi-LSTM']}")

# ── 4. DMAF ───────────────────────────────────────────────
print("\n[4/5] Training DMAF ...")
dmaf = DMAF(text_dim=TEXT_DIM, rating_dim=N_RATING)
dmaf, _ = train_model(dmaf, train_loader, val_loader, device,
                      lr=LR, epochs=EPOCHS,
                      save_path=os.path.join(CKPT_DIR, "dmaf.pt"))
results["DMAF"] = evaluate(dmaf, test_loader, device)
print(f"  DMAF: {results['DMAF']}")

# ── 5. TAMRHP (Ours) ──────────────────────────────────────
print("\n[5/5] Training TAMRHP (Ours) ...")
tamrhp = TAMRHP(text_dim=TEXT_DIM, n_temporal=N_TEMPORAL, n_rating=N_RATING)
tamrhp, history = train_model(tamrhp, train_loader, val_loader, device,
                               lr=LR, epochs=EPOCHS,
                               save_path=os.path.join(CKPT_DIR, "tamrhp_random.pt"))
results["TAMRHP (Ours)"] = evaluate(tamrhp, test_loader, device)
print(f"  TAMRHP: {results['TAMRHP (Ours)']}")

# ── Results Table ─────────────────────────────────────────
print("\n" + "="*60)
print("EXPERIMENT 1 RESULTS (Random Split)")
print("="*60)
df_res = pd.DataFrame(results).T.round(4)
df_res.index.name = "Model"
print(df_res.to_string())
df_res.to_csv(os.path.join(OUT_DIR, "exp1_results.csv"))

# ── Visualization ─────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
metrics = ["MAE", "MSE", "Spearman", "NDCG@5"]
colors  = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2"]

for ax, metric in zip(axes, metrics):
    vals   = [results[m][metric] for m in results]
    models = list(results.keys())
    bars = ax.bar(models, vals, color=colors[:len(models)])
    ax.set_title(metric)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    if metric in ["MAE","MSE"]:
        ax.set_ylabel("Lower is better")
    else:
        ax.set_ylabel("Higher is better")

plt.suptitle("Experiment 1: SOTA Benchmarking", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp1_bar_chart.png"), bbox_inches="tight")
plt.close()

# Training curve for TAMRHP
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(history["train_loss"], label="Train Loss (Huber)", color="#4C72B0")
ax2 = ax.twinx()
ax2.plot(history["val_mae"], label="Val MAE", color="#C44E52", linestyle="--")
ax.set_xlabel("Epoch")
ax.set_ylabel("Train Loss")
ax2.set_ylabel("Val MAE")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2)
ax.set_title("TAMRHP Training Curve")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp1_tamrhp_training_curve.png"))
plt.close()

# Save full results
with open(os.path.join(OUT_DIR, "exp1_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"\nExp1 complete. Results saved to {OUT_DIR}")
