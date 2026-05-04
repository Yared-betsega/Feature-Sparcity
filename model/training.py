"""
model/training.py
One-epoch and full training-loop implementations.

  train_mlp_epoch       — single weight-update pass for GradeMLP
  train_mlp             — full training loop with early stopping

  train_tab_epoch       — single weight-update pass for TabTransformer
  train_tab_model       — full training loop with early stopping
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, f1_score

from model.model_fn import GradeMLP, TabTransformer
from model.input_fn import make_mlp_loader, make_tab_loader


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# MLP — single epoch
# ---------------------------------------------------------------------------

def train_mlp_epoch(model, loader, optimizer, criterion, l1_lambda: float = 0.0):
    """
    Run one training epoch for GradeMLP.

    Returns
    -------
    float : average cross-entropy loss (+ L1 penalty) over the epoch.
    """
    model.train()
    total_loss = 0.0
    n_samples  = 0
    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(Xb)
        loss   = criterion(logits, yb)
        if l1_lambda > 0:
            loss = loss + l1_lambda * model.fc1.weight.abs().sum()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(yb)
        n_samples  += len(yb)
    return total_loss / n_samples


# ---------------------------------------------------------------------------
# MLP — full training loop
# ---------------------------------------------------------------------------

def train_mlp(
    X_tr, X_v, y_tr, y_v,
    input_dim: int,
    l1_lambda: float  = 0.0,
    lr: float         = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int   = 150,
    batch_size: int   = 512,
    patience: int     = 15,
    seed: int         = 42,
    verbose: bool     = True,
):
    """
    Train GradeMLP with AdamW + cosine-annealing LR + early stopping.

    Parameters
    ----------
    X_tr, X_v : DataFrame or ndarray
        Feature matrices (float32, NaN-free).
    y_tr, y_v : Series or ndarray
        Integer grade labels.
    input_dim : int
        Number of input features.
    l1_lambda : float
        L1 coefficient on fc1.weight  (0 = no L1 penalty).
    patience : int
        Early stopping patience on validation macro F1.

    Returns
    -------
    model : GradeMLP  (best checkpoint by val macro F1)
    history : dict
    """
    torch.manual_seed(seed)

    model     = GradeMLP(input_dim).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    train_loader = make_mlp_loader(X_tr, y_tr, batch_size=batch_size, shuffle=True)
    val_loader   = make_mlp_loader(X_v,  y_v,  batch_size=1024,       shuffle=False)

    history = {
        "train_loss":    [],
        "val_loss":      [],
        "val_macro_f1":  [],
        "val_acc":       [],
    }
    best_val_f1  = -1.0
    best_state   = None
    patience_ctr = 0

    for epoch in range(1, max_epochs + 1):
        # ── Training ──────────────────────────────────────────────────────────
        avg_train_loss = train_mlp_epoch(model, train_loader, optimizer, criterion, l1_lambda)
        scheduler.step()

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        val_loss_sum = 0.0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
                logits  = model(Xb)
                val_loss_sum += criterion(logits, yb).item() * len(yb)
                all_preds.extend(logits.argmax(1).cpu().numpy())
                all_targets.extend(yb.cpu().numpy())
        avg_val_loss = val_loss_sum / len(y_v)
        val_f1       = f1_score(all_targets, all_preds, average="macro",   zero_division=0)
        val_acc      = accuracy_score(all_targets, all_preds)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_macro_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        # ── Early stopping ────────────────────────────────────────────────────
        if val_f1 > best_val_f1:
            best_val_f1  = val_f1
            best_state   = copy.deepcopy(model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                if verbose:
                    print(f"  Early stop @ epoch {epoch}  best val macro F1={best_val_f1:.4f}")
                break

        if verbose and epoch % 20 == 0:
            print(
                f"  Ep {epoch:>3}  train_loss={avg_train_loss:.4f}  "
                f"val_loss={avg_val_loss:.4f}  val_F1={val_f1:.4f}  val_acc={val_acc:.4f}"
            )

    model.load_state_dict(best_state)
    history["best_val_f1"]    = best_val_f1
    history["epochs_trained"] = len(history["train_loss"])
    return model, history


# ---------------------------------------------------------------------------
# TabTransformer — single epoch
# ---------------------------------------------------------------------------

def train_tab_epoch(model, loader, optimizer, criterion):
    """
    Run one training epoch for TabTransformer.

    Returns
    -------
    float : average cross-entropy loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    for xc, xn, yb in loader:
        xc, xn, yb = xc.to(DEVICE), xn.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xc, xn), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# TabTransformer — full training loop
# ---------------------------------------------------------------------------

def train_tab_model(
    model: TabTransformer,
    tr_loader,
    v_loader,
    max_epochs: int   = 80,
    patience: int     = 10,
    lr: float         = 3e-4,
    weight_decay: float = 1e-4,
):
    """
    Train TabTransformer with AdamW + cosine-annealing LR + early stopping.

    Parameters
    ----------
    model : TabTransformer  (un-trained, already instantiated)
    tr_loader, v_loader : DataLoaders from make_tab_loader
    max_epochs : int
    patience : int
        Early stopping patience on validation macro F1.
    lr, weight_decay : float

    Returns
    -------
    history : dict  {"train_loss": [...], "val_f1": [...]}
    best_val_f1 : float
    """
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_f1, best_state, wait = -1.0, None, 0
    history = {"train_loss": [], "val_f1": []}
    model.to(DEVICE)

    for ep in range(max_epochs):
        avg_loss = train_tab_epoch(model, tr_loader, optimizer, criterion)
        scheduler.step()

        # Validation
        model.eval()
        preds_v, true_v = [], []
        with torch.no_grad():
            for xc, xn, yb in v_loader:
                p = model(xc.to(DEVICE), xn.to(DEVICE)).argmax(1).cpu().numpy()
                preds_v.extend(p)
                true_v.extend(yb.numpy())
        val_f1 = f1_score(true_v, preds_v, average="macro", zero_division=0)

        history["train_loss"].append(avg_loss)
        history["val_f1"].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    return history, best_val_f1
