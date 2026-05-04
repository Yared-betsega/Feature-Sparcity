"""
model/evaluation.py
Multiple evaluation metrics for both neural-network and sklearn models.

Public functions
----------------
  eval_mlp          — accuracy / macro F1 / weighted F1 for GradeMLP
  eval_tab_model    — accuracy / macro F1 / weighted F1 for TabTransformer
  compute_metrics   — generic numpy arrays → metrics dict
  per_class_report  — per-grade precision / recall / F1
  confusion_analysis— grade-pair error table from a confusion matrix
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from model.input_fn import make_mlp_loader, make_tab_loader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Generic
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Return a dict of standard multi-class metrics.

    Keys
    ----
    Accuracy, Macro F1, Weighted F1,
    Macro Precision, Macro Recall,
    _preds, _targets
    """
    return {
        "Accuracy":        round(accuracy_score(y_true, y_pred), 4),
        "Macro F1":        round(f1_score(y_true, y_pred, average="macro",     zero_division=0), 4),
        "Weighted F1":     round(f1_score(y_true, y_pred, average="weighted",  zero_division=0), 4),
        "Macro Precision": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "Macro Recall":    round(recall_score(y_true, y_pred,    average="macro", zero_division=0), 4),
        "_preds":          y_pred,
        "_targets":        y_true,
    }


# ---------------------------------------------------------------------------
# MLP evaluation
# ---------------------------------------------------------------------------

def eval_mlp(model, X, y) -> dict:
    """
    Run inference with GradeMLP and return metrics.

    Parameters
    ----------
    model : GradeMLP
    X     : DataFrame or ndarray (float32, NaN-free)
    y     : Series or ndarray of integer grade labels

    Returns
    -------
    dict with Accuracy, Macro F1, Weighted F1, _preds, _targets.
    """
    loader = make_mlp_loader(X, y, batch_size=1024, shuffle=False)
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            preds.extend(model(Xb.to(DEVICE)).argmax(1).cpu().numpy())
            targets.extend(yb.numpy())
    return compute_metrics(np.array(targets), np.array(preds))


# ---------------------------------------------------------------------------
# TabTransformer evaluation
# ---------------------------------------------------------------------------

def eval_tab_model(model, loader) -> dict:
    """
    Run inference with TabTransformer and return metrics.

    Parameters
    ----------
    model  : TabTransformer
    loader : DataLoader returned by make_tab_loader

    Returns
    -------
    dict with accuracy, macro_f1, weighted_f1, _preds, _targets
    (snake_case keys to match original notebook convention).
    """
    model.eval()
    preds_all, true_all = [], []
    with torch.no_grad():
        for xc, xn, yb in loader:
            p = model(xc.to(DEVICE), xn.to(DEVICE)).argmax(1).cpu().numpy()
            preds_all.extend(p)
            true_all.extend(yb.numpy())
    preds, true = np.array(preds_all), np.array(true_all)
    return {
        "accuracy":    round(accuracy_score(true, preds), 4),
        "macro_f1":    round(f1_score(true, preds, average="macro",    zero_division=0), 4),
        "weighted_f1": round(f1_score(true, preds, average="weighted", zero_division=0), 4),
        "_preds":      preds,
        "_targets":    true,
    }


# ---------------------------------------------------------------------------
# Per-class diagnostics
# ---------------------------------------------------------------------------

def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, grade_order: list) -> str:
    """
    Return sklearn's classification_report as a formatted string.

    Parameters
    ----------
    y_true, y_pred : integer grade arrays
    grade_order    : list of grade labels, e.g. ["A","B","C","D","F"]
    """
    return classification_report(y_true, y_pred, target_names=grade_order, zero_division=0)


def confusion_analysis(y_true: np.ndarray, y_pred: np.ndarray, grade_order: list) -> dict:
    """
    Summarise misclassification patterns.

    Returns
    -------
    dict with:
        "cm"            : confusion matrix (n_classes × n_classes)
        "cm_norm"       : row-normalised confusion matrix
        "total_errors"  : int
        "adj_errors"    : int  (errors at adjacent grade boundaries)
        "adj_pct"       : float  (adjacent errors / total errors × 100)
        "error_pairs"   : list of (true_grade, pred_grade, count) sorted descending
    """
    n = len(grade_order)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))

    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    total_errors = int(cm.sum() - np.diag(cm).sum())
    adj_errors   = int(sum(
        cm[i, i + 1] + cm[i + 1, i]
        for i in range(n - 1)
    ))
    adj_pct = 100.0 * adj_errors / total_errors if total_errors > 0 else 0.0

    error_pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                error_pairs.append((grade_order[i], grade_order[j], int(cm[i, j])))
    error_pairs.sort(key=lambda x: x[2], reverse=True)

    return {
        "cm":           cm,
        "cm_norm":      cm_norm,
        "total_errors": total_errors,
        "adj_errors":   adj_errors,
        "adj_pct":      round(adj_pct, 2),
        "error_pairs":  error_pairs,
    }
