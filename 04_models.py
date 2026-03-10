"""
Model Definitions
包含所有实验用到的模型：
- XGBoost 基线
- Bi-LSTM 基线
- DMAF（Text + Rating）
- 我们的 TAMRHP（Text + Rating + Temporal，用 GRU）
"""
import torch
import torch.nn as nn
import numpy as np


# ════════════════════════════════════════════════════════
# 1. XGBoost wrapper（sklearn API）
# ════════════════════════════════════════════════════════
def get_xgboost_model():
    from xgboost import XGBRegressor
    return XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )


# ════════════════════════════════════════════════════════
# 2. D-CNN baseline (Text only)
# ════════════════════════════════════════════════════════
class DCNN(nn.Module):
    """Simple MLP over text statistical features (16-dim)."""
    def __init__(self, text_dim=16, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, text, struct=None):
        return self.net(text).squeeze(-1)


# ════════════════════════════════════════════════════════
# 3. Bi-LSTM baseline (Text only, treats 16-dim as seq)
# ════════════════════════════════════════════════════════
class BiLSTMModel(nn.Module):
    """Treat 16-dim text features as sequence of 16 steps × 1 feature."""
    def __init__(self, input_size=1, hidden_size=32, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, text, struct=None):
        # text: (B, 16) → (B, 16, 1) as sequence
        x = text.unsqueeze(-1)   # (B, 16, 1)
        _, (h, _) = self.lstm(x)
        h = torch.cat([h[-2], h[-1]], dim=-1)  # (B, hidden*2)
        return self.fc(h).squeeze(-1)


# ════════════════════════════════════════════════════════
# 4. DMAF baseline (Text + Rating)
# ════════════════════════════════════════════════════════
class DMAF(nn.Module):
    """
    Dual-Modal Attention Fusion: Text + Rating features.
    rating_dim = len(RATING_FEATS) = 3
    """
    def __init__(self, text_dim=16, rating_dim=3, hidden=64, dropout=0.3):
        super().__init__()
        self.text_enc = nn.Sequential(
            nn.Linear(text_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.rating_enc = nn.Sequential(
            nn.Linear(rating_dim, 64), nn.ReLU(),
        )
        # Cross-attention: text attends to rating
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=4,
                                          batch_first=True, dropout=dropout)
        self.rating_proj = nn.Linear(64, hidden)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, text, struct):
        # struct: (B, total_struct_dim), first 3 dims = temporal, last 3 = rating
        # We use last 3 as rating (is_pos_5, is_neg_1, stars)
        rating = struct[:, -3:]   # (B, 3)
        t_enc  = self.text_enc(text).unsqueeze(1)         # (B, 1, H)
        r_enc  = self.rating_proj(self.rating_enc(rating)).unsqueeze(1)  # (B, 1, H)
        attn_out, _ = self.attn(t_enc, r_enc, r_enc)      # (B, 1, H)
        fused = torch.cat([attn_out.squeeze(1), t_enc.squeeze(1)], dim=-1)
        return self.fc(fused).squeeze(-1)


# ════════════════════════════════════════════════════════
# 5. TAMRHP: Temporal-Aware Multimodal (Ours)
# Text + Rating + GRU over temporal features
# ════════════════════════════════════════════════════════
class TemporalEncoder(nn.Module):
    """GRU over temporal features treated as a time-step sequence.
    Each 'time step' = one temporal feature (treat as length-T sequence)."""
    def __init__(self, n_temporal=13, gru_hidden=64, num_layers=2, dropout=0.2):
        super().__init__()
        # Project each scalar to small vector
        self.proj = nn.Linear(1, 16)
        self.gru  = nn.GRU(16, gru_hidden, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.out_dim = gru_hidden

    def forward(self, temporal):
        # temporal: (B, T)
        B, T = temporal.shape
        x = temporal.unsqueeze(-1)      # (B, T, 1)
        x = torch.relu(self.proj(x))   # (B, T, 16)
        _, h = self.gru(x)             # h: (num_layers, B, hidden)
        return h[-1]                   # (B, hidden)


class TAMRHP(nn.Module):
    """
    Temporal-Aware Multimodal Review Helpfulness Prediction
    Text (BERT embed) + Rating (MLP) + Temporal (GRU) → Fusion → Score
    """
    def __init__(self,
                 text_dim=16,
                 n_temporal=13,
                 n_rating=3,
                 gru_hidden=64,
                 text_hidden=64,
                 rating_hidden=32,
                 fuse_hidden=128,
                 dropout=0.3):
        super().__init__()

        # Text encoder
        self.text_enc = nn.Sequential(
            nn.Linear(text_dim, text_hidden),
            nn.LayerNorm(text_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Rating encoder
        self.rating_enc = nn.Sequential(
            nn.Linear(n_rating, rating_hidden),
            nn.ReLU(),
        )

        # Temporal encoder (GRU)
        self.temporal_enc = TemporalEncoder(n_temporal, gru_hidden, num_layers=2,
                                            dropout=dropout)

        total_dim = text_hidden + rating_hidden + gru_hidden

        # Hierarchical attention fusion
        self.attn_text     = nn.Linear(text_hidden, 1)
        self.attn_rating   = nn.Linear(rating_hidden, 1)
        self.attn_temporal = nn.Linear(gru_hidden, 1)

        # Final MLP
        self.fc = nn.Sequential(
            nn.Linear(total_dim, fuse_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fuse_hidden, 128),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(128, 1),
        )

        self.n_temporal = n_temporal
        self.n_rating   = n_rating

    def forward(self, text, struct):
        """
        text:   (B, text_dim)
        struct: (B, n_temporal + n_rating)  temporal first, then rating
        """
        temporal = struct[:, :self.n_temporal]   # (B, 13)
        rating   = struct[:, self.n_temporal:]   # (B, 3)

        t_enc   = self.text_enc(text)             # (B, text_hidden)
        r_enc   = self.rating_enc(rating)         # (B, rating_hidden)
        tmp_enc = self.temporal_enc(temporal)     # (B, gru_hidden)

        # Attention weights (scalar gate per modality)
        w_t   = torch.sigmoid(self.attn_text(t_enc))
        w_r   = torch.sigmoid(self.attn_rating(r_enc))
        w_tmp = torch.sigmoid(self.attn_temporal(tmp_enc))

        fused = torch.cat([t_enc * w_t, r_enc * w_r, tmp_enc * w_tmp], dim=-1)
        return self.fc(fused).squeeze(-1)


# ════════════════════════════════════════════════════════
# 6. Ablation variants
# ════════════════════════════════════════════════════════
class TextOnly(nn.Module):
    """T-only: just text features → MLP"""
    def __init__(self, text_dim=16, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
    def forward(self, text, struct=None):
        return self.net(text).squeeze(-1)


class TextRating(nn.Module):
    """T+R: text + rating"""
    def __init__(self, text_dim=16, n_rating=3, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim + n_rating, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.n_rating = n_rating
    def forward(self, text, struct):
        rating = struct[:, -self.n_rating:]
        x = torch.cat([text, rating], dim=-1)
        return self.net(x).squeeze(-1)


class TextTemporal(nn.Module):
    """T+P: text + temporal"""
    def __init__(self, text_dim=16, n_temporal=13, hidden=64, dropout=0.3):
        super().__init__()
        self.temp_enc = TemporalEncoder(n_temporal, gru_hidden=64, num_layers=2,
                                        dropout=dropout)
        self.net = nn.Sequential(
            nn.Linear(text_dim + 64, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.n_temporal = n_temporal
    def forward(self, text, struct):
        temporal = struct[:, :self.n_temporal]
        tmp_enc  = self.temp_enc(temporal)
        x = torch.cat([text, tmp_enc], dim=-1)
        return self.net(x).squeeze(-1)


class RatingTemporal(nn.Module):
    """R+P: rating + temporal (no text)"""
    def __init__(self, n_rating=3, n_temporal=13, hidden=128, dropout=0.3):
        super().__init__()
        self.temp_enc = TemporalEncoder(n_temporal, gru_hidden=64, num_layers=2,
                                        dropout=dropout)
        self.net = nn.Sequential(
            nn.Linear(n_rating + 64, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.n_temporal = n_temporal
        self.n_rating   = n_rating
    def forward(self, text, struct):
        temporal = struct[:, :self.n_temporal]
        rating   = struct[:, -self.n_rating:]
        tmp_enc  = self.temp_enc(temporal)
        x = torch.cat([rating, tmp_enc], dim=-1)
        return self.net(x).squeeze(-1)
