"""
Phase 1c: Dataset Preparation
合并结构化特征 + 文本 embedding，构建训练/验证/测试集
支持 Random Split 和 Temporal Split
输出文件供后续所有实验复用
"""
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

DATA_PATH   = r"c:\Users\21764\CodeBuddy\20260309033711\review_features.csv"
EMBED_DIR   = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\embeddings"
OUT_DIR     = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\dataset"
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLE_N = 500_000

# ── 1. 读取结构化特征 ──────────────────────────────────────
print("Loading structured features ...")
STRUCT_COLS = [
    "review_id","stars","useful","funny","cool","date",
    "month","day_of_week","hour","is_weekend",
    "review_age_days","since_user_start_days",
    "is_pos_5","is_neg_1",
    "biz_cnt_1d","biz_cnt_7d","biz_pos_ratio_7d","biz_neg_ratio_7d",
    "user_cnt_1d","user_cnt_7d","z_burst_7d",
    "business_id"
]

df = pd.read_csv(DATA_PATH, nrows=SAMPLE_N,
                 usecols=[c for c in STRUCT_COLS if c != "business_id"] + ["business_id"],
                 low_memory=False)

# business_id 可能不存在，安全处理
if "business_id" not in df.columns:
    df["business_id"] = "unknown"

print(f"Loaded {len(df):,} rows")

# ── 2. 构造 label ──────────────────────────────────────────
df["label"] = np.log1p(df["useful"].clip(lower=0).fillna(0))

# ── 3. 对齐 embedding（embed_meta 里有 review_id）──────────
print("Loading text embeddings ...")
embed_meta = pd.read_csv(os.path.join(EMBED_DIR, "embed_meta.csv"))
embeddings = np.load(os.path.join(EMBED_DIR, "text_embeddings.npy"))

# 以 embed_meta 的顺序为基准（因为 embed 是按顺序生成的）
embed_meta = embed_meta.reset_index(drop=True)
embed_df   = embed_meta.copy()
embed_df.index = embed_df.index  # 保持行号对齐

# 合并
df = df.merge(embed_meta[["review_id"]], on="review_id", how="inner").reset_index(drop=True)
# 找对应 embedding 行（embed_meta 中该 review_id 的位置）
rid_to_idx = {rid: i for i, rid in enumerate(embed_meta["review_id"])}
idx_in_embed = df["review_id"].map(rid_to_idx).values
valid_mask = ~pd.isna(pd.Series(idx_in_embed))
df = df[valid_mask].reset_index(drop=True)
idx_in_embed = df["review_id"].map(rid_to_idx).values.astype(int)
text_embed = embeddings[idx_in_embed]   # (N, 384)

print(f"Aligned {len(df):,} rows with embeddings, embed dim={text_embed.shape[1]}")

# ── 4. 结构化特征列表 ──────────────────────────────────────
TEMPORAL_FEATS = [
    "month","day_of_week","hour","is_weekend",
    "review_age_days","since_user_start_days",
    "biz_cnt_1d","biz_cnt_7d","biz_pos_ratio_7d","biz_neg_ratio_7d",
    "user_cnt_1d","user_cnt_7d","z_burst_7d"
]
RATING_FEATS = ["stars","is_pos_5","is_neg_1"]
ALL_STRUCT   = TEMPORAL_FEATS + RATING_FEATS

# 填充缺失值
for c in ALL_STRUCT:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

# ── 5. 构造两种数据集 ──────────────────────────────────────

def save_split(indices_dict, suffix, text_embed, df, ALL_STRUCT):
    for split_name, idx in indices_dict.items():
        np.save(os.path.join(OUT_DIR, f"{suffix}_{split_name}_text.npy"),
                text_embed[idx])
        np.save(os.path.join(OUT_DIR, f"{suffix}_{split_name}_struct.npy"),
                df.iloc[idx][ALL_STRUCT].values.astype(np.float32))
        np.save(os.path.join(OUT_DIR, f"{suffix}_{split_name}_label.npy"),
                df.iloc[idx]["label"].values.astype(np.float32))
        df.iloc[idx][["review_id","date","business_id","label"]].to_csv(
            os.path.join(OUT_DIR, f"{suffix}_{split_name}_meta.csv"), index=False)
    print(f"  Saved {suffix} split: { {k: len(v) for k, v in indices_dict.items()} }")

N = len(df)

# 5a. Random Split
np.random.seed(42)
all_idx = np.arange(N)
train_idx, temp_idx = train_test_split(all_idx, test_size=0.2, random_state=42)
val_idx, test_idx   = train_test_split(temp_idx, test_size=0.5, random_state=42)
print("Random Split ...")
save_split({"train": train_idx, "val": val_idx, "test": test_idx},
           "random", text_embed, df, ALL_STRUCT)

# 5b. Temporal Split（按 date 排序）
print("Temporal Split ...")
df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce")
df_sorted = df.sort_values("date_parsed").reset_index(drop=True)

# 重新排序 embedding
text_embed_sorted = text_embed[df_sorted.index.values] if False else None
# 直接用排序后的 index 重建
sorted_orig_idx = df_sorted.index.values   # 排序后在原 df 中的位置

# 按时间切分：前80% train，中10% val，后10% test
n_train = int(N * 0.80)
n_val   = int(N * 0.10)
t_train = sorted_orig_idx[:n_train]
t_val   = sorted_orig_idx[n_train:n_train+n_val]
t_test  = sorted_orig_idx[n_train+n_val:]

# 修正：df_sorted 已经是新 df，需要用 df_sorted 的行
df_s = df_sorted.reset_index(drop=True)
s_all_idx = np.arange(len(df_s))
s_train_idx = s_all_idx[:n_train]
s_val_idx   = s_all_idx[n_train:n_train+n_val]
s_test_idx  = s_all_idx[n_train+n_val:]

# 重新对齐 embedding（按 df_sorted 的 review_id）
rid_to_idx_orig = {rid: i for i, rid in enumerate(embed_meta["review_id"])}
idx_sorted_embed = df_s["review_id"].map(rid_to_idx_orig).values.astype(int)
text_embed_s     = embeddings[idx_sorted_embed]

save_split({"train": s_train_idx, "val": s_val_idx, "test": s_test_idx},
           "temporal", text_embed_s, df_s, ALL_STRUCT)

# ── 6. 业务类别模拟（用于 Exp3） ───────────────────────────
print("Simulating business categories for Exp3 ...")

# 按 business_id 计算历史均值星级和方差，高方差 ≈ 快迭代类（Electronics）
biz_stats = df.groupby("business_id")["stars"].agg(["mean","std","count"]).reset_index()
biz_stats.columns = ["business_id","biz_mean_stars","biz_std_stars","biz_review_cnt"]
biz_stats["biz_std_stars"] = biz_stats["biz_std_stars"].fillna(0)

# 高方差 + 高评论量 → "fast-iterating" (Electronics proxy)
# 低方差 + 低评论量 → "stable" (Cosmetics proxy)
std_thresh = biz_stats["biz_std_stars"].quantile(0.6)
cnt_thresh = biz_stats["biz_review_cnt"].quantile(0.6)

biz_stats["category"] = "stable"
biz_stats.loc[
    (biz_stats["biz_std_stars"] >= std_thresh) &
    (biz_stats["biz_review_cnt"] >= cnt_thresh),
    "category"
] = "fast"

df = df.merge(biz_stats[["business_id","category"]], on="business_id", how="left")
df["category"] = df["category"].fillna("stable")

fast_idx   = np.where(df["category"] == "fast")[0]
stable_idx = np.where(df["category"] == "stable")[0]
print(f"  Fast-iterating: {len(fast_idx):,}, Stable: {len(stable_idx):,}")

# 保存 category 标签供 Exp3 使用
df[["review_id","category"]].to_csv(
    os.path.join(OUT_DIR, "category_labels.csv"), index=False)

# 保存特征列名
import json
with open(os.path.join(OUT_DIR, "feature_cols.json"), "w") as f:
    json.dump({"temporal": TEMPORAL_FEATS, "rating": RATING_FEATS, "all": ALL_STRUCT}, f)

print("\nDataset preparation complete. Files saved to:", OUT_DIR)
