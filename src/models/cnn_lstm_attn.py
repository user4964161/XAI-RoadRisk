"""Spatial-Temporal CNN-LSTM with Temporal Attention for Dynamic Road Accident Risk.

Architecture:
1. Temporal Multi-Scale 1D CNN Branch:
   Extracts local sequential transition motifs from `(B, T, F)` via parallel Conv1d
   kernels (k=2 and k=3) + LayerNorm + GELU + Dropout.
2. Spatial 2D CNN Branch (optional for ablation):
   Processes a 3x3 geographic neighborhood patch `(B, C_sp, 3, 3)` containing recent
   crash lags, 4-bucket rolling counts, and training historical risk priors.
3. Stacked LSTM Backbone:
   Models longer-range temporal dependencies across the 24-hour lookback sequence.
4. Bahdanau-style Temporal Attention:
   Computes interpretable normalized weights `alpha_t` over each timestep `t=1..T`.
5. MC-Dropout Classification Head:
   Outputs binary accident-risk logits; keeping Dropout active at inference yields
   epistemic uncertainty estimates (mean probability & std).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    """Additive temporal attention returning context vector and interpretable time weights."""

    def __init__(self, hidden_dim: int, attn_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: (B, T, H)
        energy = torch.tanh(self.proj(h))       # (B, T, A)
        scores = self.score(energy).squeeze(-1) # (B, T)
        weights = torch.softmax(scores, dim=-1) # (B, T)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, H)
        return context, weights


class SpatialPatchCNN(nn.Module):
    """Compact 2D CNN encoding 3x3 neighboring cell accident context."""

    def __init__(self, in_channels: int = 3, out_dim: int = 24, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=2, padding=0),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(24, out_dim),
            nn.GELU(),
        )

    def forward(self, x_sp: torch.Tensor) -> torch.Tensor:
        return self.net(x_sp)


class SpatioTemporalCNNLSTMAttention(nn.Module):
    """CNN-LSTM with Temporal Attention and optional 2D Spatial Neighbor CNN."""

    def __init__(
        self,
        num_features: int,
        spatial_channels: int = 3,
        cnn_channels: int = 24,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        attn_dim: int = 32,
        dropout: float = 0.30,
        use_spatial_cnn: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.use_spatial_cnn = use_spatial_cnn
        self.use_attention = use_attention

        # Multi-scale 1D temporal CNN
        self.conv_k2 = nn.Conv1d(num_features, cnn_channels, kernel_size=2, padding=1)
        self.conv_k3 = nn.Conv1d(num_features, cnn_channels, kernel_size=3, padding=1)
        self.norm_t = nn.LayerNorm(cnn_channels * 2 + num_features)
        self.drop_in = nn.Dropout(dropout * 0.5)

        lstm_in = cnn_channels * 2 + num_features
        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.attention = TemporalAttention(lstm_hidden, attn_dim) if use_attention else None

        head_in = lstm_hidden
        if use_spatial_cnn:
            self.spatial_cnn = SpatialPatchCNN(in_channels=spatial_channels, out_dim=24, dropout=dropout)
            head_in += 24
        else:
            self.spatial_cnn = None

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        x_spatial: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        # x_seq: (B, T, F)
        t_len = x_seq.size(1)
        x_t = x_seq.transpose(1, 2)  # (B, F, T)
        c2 = F.gelu(self.conv_k2(x_t)[:, :, :t_len])
        c3 = F.gelu(self.conv_k3(x_t)[:, :, :t_len])
        conv_out = torch.cat([c2, c3], dim=1).transpose(1, 2)  # (B, T, 2*C)

        # Residual concat with raw scaled features for crisp attribution & gradient flow
        fused = self.drop_in(self.norm_t(torch.cat([conv_out, x_seq], dim=-1)))
        lstm_out, _ = self.lstm(fused)  # (B, T, H)

        if self.use_attention and self.attention is not None:
            ctx, attn_w = self.attention(lstm_out)
        else:
            ctx = lstm_out[:, -1, :]
            attn_w = torch.zeros(x_seq.size(0), t_len, device=x_seq.device)
            attn_w[:, -1] = 1.0

        if self.use_spatial_cnn and self.spatial_cnn is not None and x_spatial is not None:
            sp_emb = self.spatial_cnn(x_spatial)
            ctx = torch.cat([ctx, sp_emb], dim=-1)

        logit = self.head(ctx).squeeze(-1)  # (B,)
        if return_attention:
            return logit, attn_w
        return logit

    @torch.no_grad()
    def predict_proba_mc(
        self,
        x_seq: torch.Tensor,
        x_spatial: torch.Tensor | None = None,
        n_samples: int = 20,
    ) -> Dict[str, np.ndarray]:
        """Run Monte Carlo Dropout inference returning mean probability, std, and attention weights."""
        was_training = self.training
        self.eval()
        # Enable ONLY Dropout layers for MC sampling (keep BatchNorm/LayerNorm in eval mode)
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

        logits_all = []
        probs_all = []
        attn_sum = None
        for _ in range(max(1, n_samples)):
            logit, attn = self.forward(x_seq, x_spatial, return_attention=True)
            probs = torch.sigmoid(logit)
            logits_all.append(logit.detach().cpu().numpy())
            probs_all.append(probs.detach().cpu().numpy())
            attn_np = attn.detach().cpu().numpy()
            attn_sum = attn_np if attn_sum is None else (attn_sum + attn_np)

        if was_training:
            self.train()
        else:
            self.eval()

        stacked_p = np.stack(probs_all, axis=0)      # (S, B)
        stacked_l = np.stack(logits_all, axis=0)     # (S, B)
        mean_p = stacked_p.mean(axis=0)

        def _bin_entropy(p: np.ndarray) -> np.ndarray:
            pc = np.clip(p, 1e-6, 1.0 - 1e-6)
            return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))

        # Total predictive entropy H[E[p]] and BALD mutual information H[E[p]] - E[H[p]]
        pred_entropy = _bin_entropy(mean_p)
        expected_entropy = _bin_entropy(stacked_p).mean(axis=0)
        mutual_info = np.maximum(pred_entropy - expected_entropy, 0.0)

        return {
            "mean_prob": mean_p.astype(np.float32),
            "std_prob": stacked_p.std(axis=0).astype(np.float32),
            "mean_logit": stacked_l.mean(axis=0).astype(np.float32),
            "std_logit": stacked_l.std(axis=0).astype(np.float32),
            "pred_entropy": pred_entropy.astype(np.float32),
            "mutual_info": mutual_info.astype(np.float32),
            "p05": np.percentile(stacked_p, 5, axis=0).astype(np.float32),
            "p95": np.percentile(stacked_p, 95, axis=0).astype(np.float32),
            "attention_weights": (attn_sum / max(1, n_samples)).astype(np.float32),
        }
