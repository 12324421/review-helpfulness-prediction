# Temporal-Aware Multimodal Review Helpfulness Prediction

A multimodal framework that integrates **text**, **rating**, and **temporal** features to predict the helpfulness of online reviews. Built on the [Yelp Open Dataset](https://www.yelp.com/dataset).

---

## Project Structure

```
.
├── 01_eda.py                  # Exploratory Data Analysis
├── 02_text_embedding.py       # Text statistical feature extraction
├── 03_prepare_dataset.py      # Dataset preparation (random & temporal split)
├── 04_models.py               # All model architectures (DCNN, BiLSTM, DMAF, TAMRHP, ablations)
├── 05_train_utils.py          # Training loop, evaluation metrics
├── 06_exp1_baselines.py       # Exp1: SOTA benchmarking
├── 07_exp2_ablation.py        # Exp2: Modality ablation study
├── 08_exp3_category.py        # Exp3: Cross-category generalization
├── 09_exp4_temporal_split.py  # Exp4: Temporal vs random split
├── run_all.py                 # One-click run all experiments
├── review_features.csv        # Pre-engineered features (25 features, ~8M reviews)
├── preprocess.md              # Feature documentation
└── outputs/
    ├── dataset/               # Processed numpy arrays & meta CSVs
    ├── checkpoints/           # Saved model weights (.pt)
    ├── exp1/                  # Exp1 results & figures
    ├── exp2/                  # Exp2 results & figures
    ├── exp3/                  # Exp3 results & figures
    └── exp4/                  # Exp4 results & figures
```

---

## Features (25 total)

| Category | Features |
|----------|----------|
| **Raw** | `review_id`, `user_id`, `business_id`, `stars`, `useful`, `text`, `date` |
| **Seasonality** | `month`, `day_of_week`, `hour`, `is_weekend` |
| **Relative Time** | `review_age_days`, `since_user_start_days` |
| **Rating** | `is_pos_5`, `is_neg_1` |
| **Business Rhythm** | `biz_cnt_1d`, `biz_cnt_7d`, `biz_pos_ratio_7d`, `biz_neg_ratio_7d` |
| **User Rhythm** | `user_cnt_1d`, `user_cnt_7d` |
| **Burst** | `z_burst_7d` |

See [`preprocess.md`](preprocess.md) for detailed field descriptions.

---

## Model Architecture: TAMRHP

**Temporal-Aware Multimodal Review Helpfulness Prediction Network**

```
Review Text  ──► Text MLP ──────────────────────┐
Review Rating ──► Rating MLP ───────────────────┼──► Fusion MLP ──► Helpfulness Score
Temporal Seq  ──► GRU Encoder ─────────────────┘
```

- **Text branch**: 16-dim statistical text features → MLP
- **Rating branch**: 3-dim rating features (`stars`, `is_pos_5`, `is_neg_1`) → MLP
- **Temporal branch**: 13 temporal features → GRU encoder
- **Fusion**: Concatenation → Hierarchical MLP → scalar regression output

**Target**: `log1p(useful_votes)` — log-transformed helpfulness votes

---

## Experiments

### Exp1: SOTA Benchmarking

Compare TAMRHP against baselines on random split (80/20).

| Model | MAE↓ | Spearman↑ | NDCG@5↑ |
|-------|------|-----------|---------|
| XGBoost (T+R) | 0.4553 | 0.4339 | 0.7921 |
| D-CNN | 0.4852 | 0.3444 | 0.7631 |
| Bi-LSTM | 0.4799 | 0.3471 | 0.7632 |
| DMAF | 0.4822 | 0.3565 | 0.7666 |
| **TAMRHP (Ours)** | **0.4743** | **0.3731** | **0.7719** |

### Exp2: Modality Ablation

| Variant | MAE↓ | Spearman↑ |
|---------|------|-----------|
| T-only | 0.4813 | 0.3485 |
| T+R | 0.4805 | 0.3491 |
| T+P (Text+Temporal) | 0.4771 | 0.3690 |
| R+P (Rating+Temporal) | 0.5125 | 0.2275 |
| **T+R+P (Ours)** | **0.4727** | **0.3814** |

> Temporal features contribute more than rating features alone (T+P > T+R).

### Exp3: Cross-Category Generalization

| Scenario | MAE↓ | Spearman↑ |
|----------|------|-----------|
| Fast (in-domain) | 0.5223 | 0.3756 |
| Fast → Stable (transfer) | 0.4716 | 0.3737 |
| Stable (in-domain) | 0.4604 | 0.3861 |
| Stable → Fast (transfer) | 0.5294 | 0.3479 |

> Fast-iterating category models transfer effectively to stable categories.  
> Top temporal features: `user_cnt_7d`, `review_age_days`, `z_burst_7d`.

### Exp4: Temporal vs Random Split

| Protocol | MAE↓ | Spearman↑ | NDCG@5↑ |
|----------|------|-----------|---------|
| Random Split | 0.4732 | 0.3786 | 0.7728 |
| Temporal Split | 0.4562 | 0.2430 | 0.6691 |

> Random split overestimates performance by **~3.73%** (MAE). Temporal split reveals the true generalization gap to future reviews.

---

## Installation

```bash
pip install numpy pandas scikit-learn xgboost torch matplotlib seaborn scipy
```

---

## Usage

### Run all experiments at once
```bash
python run_all.py
```

### Run individual steps
```bash
python 01_eda.py                  # EDA figures
python 02_text_embedding.py       # Extract text features
python 03_prepare_dataset.py      # Prepare datasets
python 06_exp1_baselines.py       # Exp1
python 07_exp2_ablation.py        # Exp2
python 08_exp3_category.py        # Exp3
python 09_exp4_temporal_split.py  # Exp4
```

All outputs (figures, CSVs, model checkpoints) are saved to `outputs/`.

---

## Dataset

[Yelp Open Dataset](https://www.yelp.com/dataset) — 8+ million reviews.  
The pre-engineered feature file `review_features.csv` (~4.9 GB) is **not included** in this repository due to size constraints. Please run the feature engineering pipeline on the raw Yelp dataset.

---

## Team

| Role | Member |
|------|--------|
| Data Processing | @Gu |
| Model Development | @Miao Zhe, @Zimo |
| Evaluation & Figures | @Wendy |
| Experimental Design | @Jinxin |
| Technical Report | All |
