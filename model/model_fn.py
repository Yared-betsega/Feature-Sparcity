"""
model/model_fn.py
Neural-network model definitions.

  GradeMLP        — flat feedforward MLP (Task 4)
  TabTransformerLayer — single Transformer encoder block (Task 5)
  TabTransformer  — full TabTransformer with attention-importance API (Task 5)
"""

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class GradeMLP(nn.Module):
    """
    Feedforward MLP for 5-class energy-grade prediction.

    Architecture
    ------------
    Input(d) → Linear(d, 256) → BN → ReLU → Dropout(0.3)
             → Linear(256, 128) → BN → ReLU → Dropout(0.3)
             → Linear(128, 64) → ReLU → Dropout(0.2)
             → Linear(64, 5)

    ``self.fc1`` is named explicitly so its weights can be targeted by the
    optional L1 penalty in the training loop.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 5,
        dropout1: float = 0.3,
        dropout2: float = 0.3,
        dropout3: float = 0.2,
    ):
        super().__init__()

        # First block (L1 penalty target)
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)

        # Second block
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)

        # Third block
        self.fc3 = nn.Linear(128, 64)

        # Output
        self.out = nn.Linear(64, num_classes)

        self.relu  = nn.ReLU()
        self.drop1 = nn.Dropout(dropout1)
        self.drop2 = nn.Dropout(dropout2)
        self.drop3 = nn.Dropout(dropout3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.relu(self.bn1(self.fc1(x))))
        x = self.drop2(self.relu(self.bn2(self.fc2(x))))
        x = self.drop3(self.relu(self.fc3(x)))
        return self.out(x)   # raw logits


# ---------------------------------------------------------------------------
# TabTransformer
# ---------------------------------------------------------------------------

class TabTransformerLayer(nn.Module):
    """Single Transformer encoder block that retains attention weights."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(d_model, n_heads,
                                           dropout=dropout, batch_first=True)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)
        self.last_attn_weights = None   # (B, n_cat, n_cat) stored after each forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, attn_w = self.attn(x, x, x)
        self.last_attn_weights = attn_w.detach()
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class TabTransformer(nn.Module):
    """
    TabTransformer (Huang et al., 2020).

    Categorical features  →  per-feature Embedding  →  Transformer encoder
    Numerical features    →  concatenated with flattened attention output
    Classification head   →  two-layer GELU MLP with LayerNorm input

    Parameters
    ----------
    cat_vocab_sizes : list[int]
        Vocabulary size of each categorical feature (before +1 safety margin).
    n_num : int
        Number of numeric features fed directly to the MLP head.
    d_model : int
        Embedding / attention dimension.
    n_heads : int
        Number of attention heads.
    n_layers : int
        Number of Transformer encoder blocks.
    mlp_hidden : int
        Hidden size of the classification MLP head.
    dropout : float
    n_classes : int
    """

    def __init__(
        self,
        cat_vocab_sizes: list,
        n_num: int,
        d_model: int    = 32,
        n_heads: int    = 4,
        n_layers: int   = 2,
        mlp_hidden: int = 128,
        dropout: float  = 0.1,
        n_classes: int  = 5,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(v + 1, d_model) for v in cat_vocab_sizes
        ])
        self.tf_layers = nn.ModuleList([
            TabTransformerLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        mlp_in = len(cat_vocab_sizes) * d_model + n_num
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(mlp_in),
            nn.Linear(mlp_in,          mlp_hidden),      nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden,      mlp_hidden // 2), nn.GELU(), nn.Dropout(dropout / 2),
            nn.Linear(mlp_hidden // 2, n_classes),
        )

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        embs = torch.stack(
            [e(x_cat[:, i]) for i, e in enumerate(self.embeddings)], dim=1
        )
        for layer in self.tf_layers:
            embs = layer(embs)
        flat = embs.reshape(embs.size(0), -1)
        return self.mlp_head(torch.cat([flat, x_num], dim=1))

    @torch.no_grad()
    def get_attention_importance(self, cat_tensor: torch.Tensor) -> np.ndarray:
        """
        Run a forward pass and return the last-layer mean attention matrix
        (n_cat × n_cat) averaged over all supplied samples.

        Column sums ≈ total attention received = architecture-native feature
        importance.
        """
        self.eval()
        embs = torch.stack(
            [e(cat_tensor[:, i]) for i, e in enumerate(self.embeddings)], dim=1
        )
        for layer in self.tf_layers:
            embs = layer(embs)
        return self.tf_layers[-1].last_attn_weights.mean(0).cpu().numpy()
