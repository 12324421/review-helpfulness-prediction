"""
Phase 1b: Text Feature Extraction (Lightweight)
用文本统计特征代替 BERT embedding，速度极快
特征维度：16 维
"""
import pandas as pd
import numpy as np
import os
import re

DATA_PATH = r"c:\Users\21764\CodeBuddy\20260309033711\review_features.csv"
OUT_DIR   = r"c:\Users\21764\CodeBuddy\20260309033711\outputs\embeddings"
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLE_N  = 500_000
CHUNK_SIZE = 50_000

print("Extracting text features (lightweight) ...")


def extract_text_features(text_series: pd.Series) -> np.ndarray:
    """
    提取 16 维文本统计特征：
    0  char_count         字符总数
    1  word_count         单词数
    2  sentence_count     句子数（按 . ! ? 分割）
    3  avg_word_len       平均词长
    4  avg_sentence_len   平均句长（词数）
    5  uppercase_ratio    大写字母占比
    6  exclaim_count      感叹号数量
    7  question_count     问号数量
    8  digit_ratio        数字字符占比
    9  punct_ratio        标点占比
    10 unique_word_ratio  词汇多样性（unique words / total words）
    11 capital_word_count 首字母大写单词数
    12 long_word_ratio    长词占比（>= 7字符）
    13 stop_word_ratio    停用词占比（简单高频词）
    14 pos_word_count     积极词数（简单词典）
    15 neg_word_count     消极词数（简单词典）
    """
    STOP_WORDS = {
        "the","a","an","is","are","was","were","be","been","being",
        "have","has","had","do","does","did","will","would","could",
        "should","may","might","shall","to","of","in","for","on",
        "with","at","by","from","as","it","its","this","that","and",
        "or","but","not","i","we","you","he","she","they","my","your"
    }
    POS_WORDS = {
        "great","good","excellent","amazing","wonderful","fantastic",
        "love","best","perfect","awesome","delicious","friendly",
        "clean","recommend","enjoyed","fresh","nice","helpful","happy"
    }
    NEG_WORDS = {
        "bad","terrible","awful","horrible","worst","disappointing",
        "poor","rude","dirty","disgusting","never","cold","slow",
        "wrong","complaint","unprofessional","ridiculous","disgusted"
    }

    texts = text_series.fillna("").astype(str)
    feats = np.zeros((len(texts), 16), dtype=np.float32)

    for i, text in enumerate(texts):
        if not text.strip():
            continue

        words     = text.split()
        chars     = list(text)
        n_chars   = max(len(chars), 1)
        n_words   = max(len(words), 1)
        sentences = re.split(r'[.!?]+', text)
        sentences = [s for s in sentences if s.strip()]
        n_sents   = max(len(sentences), 1)

        words_lower = [w.lower().strip(".,!?\"'") for w in words]

        feats[i, 0]  = n_chars
        feats[i, 1]  = n_words
        feats[i, 2]  = n_sents
        feats[i, 3]  = np.mean([len(w) for w in words]) if words else 0
        feats[i, 4]  = n_words / n_sents
        feats[i, 5]  = sum(1 for c in chars if c.isupper()) / n_chars
        feats[i, 6]  = text.count("!")
        feats[i, 7]  = text.count("?")
        feats[i, 8]  = sum(1 for c in chars if c.isdigit()) / n_chars
        feats[i, 9]  = sum(1 for c in chars if c in ".,!?;:\"'()-") / n_chars
        feats[i, 10] = len(set(words_lower)) / n_words
        feats[i, 11] = sum(1 for w in words if w and w[0].isupper())
        feats[i, 12] = sum(1 for w in words_lower if len(w) >= 7) / n_words
        feats[i, 13] = sum(1 for w in words_lower if w in STOP_WORDS) / n_words
        feats[i, 14] = sum(1 for w in words_lower if w in POS_WORDS)
        feats[i, 15] = sum(1 for w in words_lower if w in NEG_WORDS)

    return feats


# ── 分块读取处理 ──────────────────────────────────────────
all_feats   = []
all_meta    = []
rows_read   = 0

reader = pd.read_csv(DATA_PATH,
                     usecols=["review_id", "text", "useful"],
                     chunksize=CHUNK_SIZE,
                     low_memory=False)

for chunk_idx, chunk in enumerate(reader):
    chunk = chunk.dropna(subset=["text"]).reset_index(drop=True)
    feats = extract_text_features(chunk["text"])
    all_feats.append(feats)
    all_meta.append(chunk[["review_id", "useful"]])
    rows_read += len(chunk)
    print(f"  Processed {rows_read:,} rows ...")
    if rows_read >= SAMPLE_N:
        break

embeddings = np.vstack(all_feats)[:SAMPLE_N]
meta_df    = pd.concat(all_meta, ignore_index=True).iloc[:SAMPLE_N]

print(f"Done. Shape: {embeddings.shape}")

# ── 归一化（对数变换+标准化） ─────────────────────────────
# 对 char/word/sentence count 做 log1p 压缩
for col in [0, 1, 2, 6, 7, 11, 14, 15]:
    embeddings[:, col] = np.log1p(embeddings[:, col])

# 标准化到 [0,1]
col_min = embeddings.min(axis=0)
col_max = embeddings.max(axis=0)
col_range = np.where(col_max - col_min > 0, col_max - col_min, 1.0)
embeddings = (embeddings - col_min) / col_range

np.save(os.path.join(OUT_DIR, "text_embeddings.npy"), embeddings.astype(np.float32))
meta_df.to_csv(os.path.join(OUT_DIR, "embed_meta.csv"), index=False)

print(f"Saved text_embeddings.npy (shape={embeddings.shape}) and embed_meta.csv")
print("Text feature names:")
feat_names = [
    "char_count","word_count","sentence_count","avg_word_len","avg_sentence_len",
    "uppercase_ratio","exclaim_count","question_count","digit_ratio","punct_ratio",
    "unique_word_ratio","capital_word_count","long_word_ratio","stop_word_ratio",
    "pos_word_count","neg_word_count"
]
for i, name in enumerate(feat_names):
    print(f"  [{i:2d}] {name}")
