"""
Experiment 3: Cross-Category Generalization
Train on fast-iterating businesses, test on stable businesses
Evaluate temporal feature importance transfer
"""
import numpy as np
import pandas as pd
import os, json, torch
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from train_utils import ReviewDataset, train_model, evaluate
from models import TAMRHP

DATASET_DIR = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\dataset"
OUT_DIR     = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\exp3"
CKPT_DIR    = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

N_TEMPORAL = 13
N_RATING   = 3
BATCH_SIZE = 512
EPOCHS     = 25
LR         = 1e-3

# ── Load full random split data ────────────────────────────
print("Loading data ...")
text_train   = np.load(os.path.join(DATASET_DIR, "random_train_text.npy"))
struct_train = np.load(os.path.join(DATASET_DIR, "random_train_struct.npy"))
label_train  = np.load(os.path.join(DATASET_DIR, "random_train_label.npy"))
text_test    = np.load(os.path.join(DATASET_DIR, "random_test_text.npy"))
struct_test  = np.load(os.path.join(DATASET_DIR, "random_test_struct.npy"))
label_test   = np.load(os.path.join(DATASET_DIR, "random_test_label.npy"))

# Load category meta
cat_train = pd.read_csv(os.path.join(DATASET_DIR, "random_train_meta.csv"))
cat_test  = pd.read_csv(os.path.join(DATASET_DIR, "random_test_meta.csv"))
cat_all   = pd.read_csv(os.path.join(DATASET_DIR, "category_labels.csv"))

# Merge category
cat_train = cat_train.merge(cat_all, on="review_id", how="left")
cat_train["category"] = cat_train["category"].fillna("stable")
cat_test  = cat_test.merge(cat_all, on="review_id", how="left")
cat_test["category"]  = cat_test["category"].fillna("stable")

fast_train_idx   = np.where(cat_train["category"] == "fast")[0]
stable_train_idx = np.where(cat_train["category"] == "stable")[0]
fast_test_idx    = np.where(cat_test["category"]  == "fast")[0]
stable_test_idx  = np.where(cat_test["category"]  == "stable")[0]

print(f"Train fast: {len(fast_train_idx):,}, stable: {len(stable_train_idx):,}")
print(f"Test  fast: {len(fast_test_idx):,},  stable: {len(stable_test_idx):,}")

TEXT_DIM = text_train.shape[1]

def make_subset_loader(text, struct, label, idx, batch_size, shuffle=False):
    ds = ReviewDataset(text[idx], struct[idx], label[idx])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

# ── Scenario A: Train on FAST, test on FAST (in-domain) ───
print("\n[A] Train on FAST, Test on FAST (in-domain) ...")
fast_train_loader = make_subset_loader(
    text_train, struct_train, label_train, fast_train_idx, BATCH_SIZE, shuffle=True)
fast_val_loader   = make_subset_loader(
    text_test,  struct_test,  label_test,  fast_test_idx,  BATCH_SIZE)
stable_test_loader = make_subset_loader(
    text_test,  struct_test,  label_test,  stable_test_idx, BATCH_SIZE)

model_fast = TAMRHP(text_dim=TEXT_DIM, n_temporal=N_TEMPORAL, n_rating=N_RATING)
model_fast, _ = train_model(model_fast, fast_train_loader, fast_val_loader, device,
                             lr=LR, epochs=EPOCHS,
                             save_path=os.path.join(CKPT_DIR, "tamrhp_fast.pt"))

metrics_fast_indomain  = evaluate(model_fast, fast_val_loader, device)
metrics_fast_transfer  = evaluate(model_fast, stable_test_loader, device)

print(f"  In-domain (Fast→Fast):        {metrics_fast_indomain}")
print(f"  Transfer  (Fast→Stable):      {metrics_fast_transfer}")

# ── Scenario B: Train on STABLE, test on STABLE (in-domain) ─
print("\n[B] Train on STABLE, Test on STABLE (in-domain) ...")
stable_train_loader = make_subset_loader(
    text_train, struct_train, label_train, stable_train_idx, BATCH_SIZE, shuffle=True)

model_stable = TAMRHP(text_dim=TEXT_DIM, n_temporal=N_TEMPORAL, n_rating=N_RATING)
model_stable, _ = train_model(model_stable, stable_train_loader, stable_test_loader, device,
                               lr=LR, epochs=EPOCHS,
                               save_path=os.path.join(CKPT_DIR, "tamrhp_stable.pt"))

metrics_stable_indomain = evaluate(model_stable, stable_test_loader, device)
metrics_stable_transfer = evaluate(model_stable, fast_val_loader, device)

print(f"  In-domain (Stable→Stable):    {metrics_stable_indomain}")
print(f"  Transfer  (Stable→Fast):      {metrics_stable_transfer}")

# ── Compute degradation ────────────────────────────────────
if metrics_fast_indomain["MAE"] > 0:
    degradation_fast2stable = (
        (metrics_fast_transfer["MAE"] - metrics_fast_indomain["MAE"]) /
        metrics_fast_indomain["MAE"] * 100
    )
    print(f"\nFast→Stable MAE degradation: {degradation_fast2stable:+.1f}%")

if metrics_stable_indomain["MAE"] > 0:
    degradation_stable2fast = (
        (metrics_stable_transfer["MAE"] - metrics_stable_indomain["MAE"]) /
        metrics_stable_indomain["MAE"] * 100
    )
    print(f"Stable→Fast MAE degradation: {degradation_stable2fast:+.1f}%")

# ── Results ────────────────────────────────────────────────
results = {
    "Fast (in-domain)":    metrics_fast_indomain,
    "Fast→Stable (transfer)": metrics_fast_transfer,
    "Stable (in-domain)":  metrics_stable_indomain,
    "Stable→Fast (transfer)": metrics_stable_transfer,
}

df_res = pd.DataFrame(results).T.round(4)
df_res.index.name = "Scenario"
print("\n" + "="*60)
print("EXPERIMENT 3 RESULTS: Cross-Category Generalization")
print("="*60)
print(df_res.to_string())
df_res.to_csv(os.path.join(OUT_DIR, "exp3_results.csv"))

# ── Visualization ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
scenarios = list(results.keys())
colors    = ["#4C72B0","#4C72B0","#55A868","#55A868"]
hatches   = ["","///","","///"]

for ax, metric in zip(axes, ["MAE", "Spearman"]):
    vals = [results[s][metric] for s in scenarios]
    bars = ax.bar(scenarios, vals,
                  color=colors, hatch=hatches, edgecolor="white")
    ax.set_title(f"{metric} by Transfer Scenario", fontweight="bold")
    ax.set_xticklabels(scenarios, rotation=20, ha="right", fontsize=9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(metric)

plt.suptitle("Experiment 3: Cross-Category Generalization", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp3_transfer.png"), bbox_inches="tight")
plt.close()

# ── Feature importance via permutation ────────────────────
from train_utils import ReviewDataset
import torch

print("\nComputing temporal feature importance (permutation) ...")
feat_names = [
    "month","day_of_week","hour","is_weekend",
    "review_age_days","since_user_start_days",
    "biz_cnt_1d","biz_cnt_7d","biz_pos_ratio_7d","biz_neg_ratio_7d",
    "user_cnt_1d","user_cnt_7d","z_burst_7d"
]

base_metrics = evaluate(model_fast, fast_val_loader, device)
base_mae = base_metrics["MAE"]

importance = {}
model_fast.eval()
for feat_idx, feat_name in enumerate(feat_names):
    total_mae = 0
    n_batches = 0
    with torch.no_grad():
        for text, struct, label in fast_val_loader:
            text, struct = text.to(device), struct.to(device)
            struct_perm = struct.clone()
            # Permute this feature
            perm_idx = torch.randperm(struct_perm.size(0))
            struct_perm[:, feat_idx] = struct_perm[perm_idx, feat_idx]
            preds = model_fast(text, struct_perm).cpu().numpy()
            total_mae += float(np.mean(np.abs(preds - label.numpy())))
            n_batches += 1
    perm_mae = total_mae / n_batches
    importance[feat_name] = perm_mae - base_mae

print("Feature importance (ΔMAE when permuted, higher = more important):")
imp_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
for name, delta in imp_sorted:
    print(f"  {name:30s}: +{delta:.4f}")

fig, ax = plt.subplots(figsize=(10, 5))
names = [x[0] for x in imp_sorted]
deltas = [x[1] for x in imp_sorted]
bars = ax.bar(names, deltas, color=["#C44E52" if d > 0 else "#4C72B0" for d in deltas])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Temporal Feature Importance (Permutation, Fast-iterating category)")
ax.set_ylabel("ΔMAE (higher = more important)")
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "exp3_feature_importance.png"), bbox_inches="tight")
plt.close()

with open(os.path.join(OUT_DIR, "exp3_results.json"), "w") as f:
    json.dump({"results": results, "feature_importance": importance}, f, indent=2)

print(f"\nExp3 complete. Results saved to {OUT_DIR}")
