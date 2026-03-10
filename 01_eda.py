"""
Phase 1: Exploratory Data Analysis
分析评分分布、时序模式、有用性分布
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 120

DATA_PATH = r"c:\Users\21764\CodeBuddy\20260309033711\review_features.csv"
OUT_DIR   = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\eda"
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLE_N = 500_000   # 读取50万行做EDA

print("Loading data ...")
df = pd.read_csv(DATA_PATH, nrows=SAMPLE_N, low_memory=False)
print(f"Loaded {len(df):,} rows, {df.shape[1]} cols")

# ── 基本信息 ──────────────────────────────────────────────
print("\n── Basic Info ──")
print(df.dtypes)
print(df.describe())

# ── Label 构造 ────────────────────────────────────────────
df["label"] = np.log1p(df["useful"].clip(lower=0))

# ── 1. 评分分布 ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

stars_cnt = df["stars"].value_counts().sort_index()
axes[0].bar(stars_cnt.index, stars_cnt.values, color=sns.color_palette("muted", 5))
axes[0].set_title("Star Rating Distribution")
axes[0].set_xlabel("Stars")
axes[0].set_ylabel("Count")

axes[1].hist(df["label"], bins=50, color="#4C72B0", edgecolor="white")
axes[1].set_title("Helpfulness Label Distribution (log1p(useful))")
axes[1].set_xlabel("log1p(useful)")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig1_rating_helpfulness_dist.png"))
plt.close()
print("Saved fig1")

# ── 2. 时序模式 ────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# 2a 月份分布
month_cnt = df["month"].value_counts().sort_index()
axes[0, 0].bar(month_cnt.index, month_cnt.values, color="#55A868")
axes[0, 0].set_title("Review Volume by Month")
axes[0, 0].set_xlabel("Month")

# 2b 星期分布
dow_cnt = df["day_of_week"].value_counts().sort_index()
labels = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
axes[0, 1].bar(range(7), [dow_cnt.get(i, 0) for i in range(7)], color="#C44E52")
axes[0, 1].set_xticks(range(7))
axes[0, 1].set_xticklabels(labels)
axes[0, 1].set_title("Review Volume by Day of Week")

# 2c 小时分布
hour_cnt = df["hour"].value_counts().sort_index()
axes[1, 0].bar(hour_cnt.index, hour_cnt.values, color="#8172B2")
axes[1, 0].set_title("Review Volume by Hour")
axes[1, 0].set_xlabel("Hour of Day")

# 2d review_age_days vs label
sample = df[["review_age_days", "label"]].dropna().sample(min(10000, len(df)))
axes[1, 1].scatter(sample["review_age_days"], sample["label"],
                   alpha=0.05, s=5, color="#DD8452")
axes[1, 1].set_title("Review Age vs Helpfulness")
axes[1, 1].set_xlabel("review_age_days")
axes[1, 1].set_ylabel("log1p(useful)")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig2_temporal_patterns.png"))
plt.close()
print("Saved fig2")

# ── 3. 周末效应 ────────────────────────────────────────────
weekend_stats = df.groupby("is_weekend")["label"].agg(["mean","median","std"])
weekend_stats.index = ["Weekday","Weekend"]
print("\nWeekend Effect:\n", weekend_stats)

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(weekend_stats.index, weekend_stats["mean"],
       yerr=weekend_stats["std"]/np.sqrt(len(df))*100,
       color=["#4C72B0","#C44E52"], capsize=5)
ax.set_title("Mean Helpfulness: Weekday vs Weekend")
ax.set_ylabel("Mean log1p(useful)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig3_weekend_effect.png"))
plt.close()
print("Saved fig3")

# ── 4. z_burst_7d vs helpfulness ──────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
sample2 = df[["z_burst_7d","label"]].dropna().sample(min(10000, len(df)))
ax.scatter(sample2["z_burst_7d"].clip(-3, 10), sample2["label"],
           alpha=0.05, s=5, color="#4C72B0")
ax.set_title("Burst Intensity (z_burst_7d) vs Helpfulness")
ax.set_xlabel("z_burst_7d (clipped at [-3,10])")
ax.set_ylabel("log1p(useful)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig4_burst_vs_helpfulness.png"))
plt.close()
print("Saved fig4")

# ── 5. 相关性热图 ──────────────────────────────────────────
num_cols = ["stars","useful","label","month","day_of_week","hour","is_weekend",
            "review_age_days","since_user_start_days","is_pos_5","is_neg_1",
            "biz_cnt_1d","biz_cnt_7d","biz_pos_ratio_7d","biz_neg_ratio_7d",
            "user_cnt_1d","user_cnt_7d","z_burst_7d"]
num_cols = [c for c in num_cols if c in df.columns]
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            ax=ax, annot_kws={"size": 7})
ax.set_title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig5_correlation_heatmap.png"))
plt.close()
print("Saved fig5")

# ── 6. 有用性稀疏性分析 ────────────────────────────────────
zero_ratio = (df["useful"] == 0).mean()
print(f"\nHelpfulness sparsity: {zero_ratio:.2%} reviews have 0 useful votes")

fig, ax = plt.subplots(figsize=(6, 4))
useful_clipped = df["useful"].clip(upper=20).value_counts().sort_index()
ax.bar(useful_clipped.index, useful_clipped.values, color="#4C72B0")
ax.set_title(f"Useful Vote Distribution (clipped @20)\nZero ratio: {zero_ratio:.1%}")
ax.set_xlabel("useful votes")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig6_useful_sparsity.png"))
plt.close()
print("Saved fig6")

# ── 保存统计摘要 ──────────────────────────────────────────
summary = {
    "total_rows_sampled": len(df),
    "zero_useful_ratio": round(zero_ratio, 4),
    "mean_useful": round(df["useful"].mean(), 4),
    "median_useful": round(df["useful"].median(), 4),
    "mean_label": round(df["label"].mean(), 4),
    "weekend_mean_label": round(df[df["is_weekend"]==1]["label"].mean(), 4),
    "weekday_mean_label": round(df[df["is_weekend"]==0]["label"].mean(), 4),
}
import json
with open(os.path.join(OUT_DIR, "eda_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nEDA complete. All figures saved to:", OUT_DIR)
print("Summary:", summary)
