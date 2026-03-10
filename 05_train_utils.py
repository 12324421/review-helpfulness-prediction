"""
Training Utilities
通用训练循环、评估指标、DataLoader
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.stats import spearmanr
import os


# ── Dataset ──────────────────────────────────────────────
class ReviewDataset(Dataset):
    def __init__(self, text, struct, label):
        self.text   = torch.tensor(text,   dtype=torch.float32)
        self.struct = torch.tensor(struct, dtype=torch.float32)
        self.label  = torch.tensor(label,  dtype=torch.float32)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return self.text[idx], self.struct[idx], self.label[idx]


def make_loader(split_dir, prefix, batch_size=512, shuffle=False):
    text   = np.load(os.path.join(split_dir, f"{prefix}_text.npy"))
    struct = np.load(os.path.join(split_dir, f"{prefix}_struct.npy"))
    label  = np.load(os.path.join(split_dir, f"{prefix}_label.npy"))
    ds = ReviewDataset(text, struct, label)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=False)


# ── NDCG@k ────────────────────────────────────────────────
def ndcg_at_k(y_true, y_pred, k=5):
    """
    Compute NDCG@k for a batch of predictions.
    Groups by equal-size chunks of k (simplified).
    """
    assert len(y_true) == len(y_pred)
    n = len(y_true)
    if n < k:
        return float("nan")

    # Evaluate over random groups of k
    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    groups = [idx[i:i+k] for i in range(0, n - k + 1, k)]

    ndcg_scores = []
    for g in groups:
        gt   = y_true[g]
        pred = y_pred[g]
        order = np.argsort(-pred)
        ideal = np.argsort(-gt)
        gains = (2 ** gt[order] - 1) / np.log2(np.arange(2, len(g) + 2))
        ideal_gains = (2 ** gt[ideal] - 1) / np.log2(np.arange(2, len(g) + 2))
        dcg  = gains.sum()
        idcg = ideal_gains.sum()
        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(ndcg_scores))


# ── Evaluate ─────────────────────────────────────────────
def evaluate(model, loader, device, return_preds=False):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for text, struct, label in loader:
            text, struct = text.to(device), struct.to(device)
            preds = model(text, struct).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(label.numpy())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    mae  = float(np.mean(np.abs(preds - labels)))
    mse  = float(np.mean((preds - labels) ** 2))
    corr, _ = spearmanr(preds, labels)
    ndcg = ndcg_at_k(labels, preds, k=5)

    metrics = {"MAE": mae, "MSE": mse, "Spearman": corr, "NDCG@5": ndcg}
    if return_preds:
        return metrics, preds, labels
    return metrics


# ── Train ─────────────────────────────────────────────────
def train_model(model, train_loader, val_loader, device,
                lr=1e-3, epochs=20, patience=5,
                save_path=None, verbose=True):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=2, factor=0.5)
    criterion = nn.HuberLoss(delta=1.0)

    best_val_mae = float("inf")
    patience_cnt = 0
    history = {"train_loss": [], "val_mae": [], "val_spearman": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0
        for text, struct, label in train_loader:
            text, struct, label = text.to(device), struct.to(device), label.to(device)
            optimizer.zero_grad()
            pred = model(text, struct)
            loss = criterion(pred, label)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / n_batches
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["MAE"])

        history["train_loss"].append(avg_loss)
        history["val_mae"].append(val_metrics["MAE"])
        history["val_spearman"].append(val_metrics["Spearman"])

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  Epoch {epoch:3d} | loss={avg_loss:.4f} | "
                  f"val_MAE={val_metrics['MAE']:.4f} | "
                  f"val_Spearman={val_metrics['Spearman']:.4f}")

        if val_metrics["MAE"] < best_val_mae:
            best_val_mae = val_metrics["MAE"]
            patience_cnt = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                if verbose:
                    print(f"  Early stop at epoch {epoch}")
                break

    # Load best
    if save_path and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))

    return model, history
