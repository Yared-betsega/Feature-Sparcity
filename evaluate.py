"""
evaluate.py
Load saved model weights and run full evaluation on the test set.

Calls evaluation.py for all metrics and produces:
  - Classification report (per-grade P / R / F1)
  - Confusion matrix (saved as PNG)
  - Per-class error analysis (grade-boundary difficulty table)
  - Borough-level grade distribution
  - Attention-importance heatmap  (TabTransformer only)

Usage
-----
    python evaluate.py --model-path experiments/run_01/TT-E.pt
                       --model-type tab
                       [--data-dir data]
                       [--out-dir experiments/run_01]

    python evaluate.py --model-path experiments/run_01/MLP-Full.pt
                       --model-type mlp
                       [--input-dim 128]
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")   # headless rendering for saving PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from model.utils import SPARSE_FEATURES, TARGET, GRADE_ORDER, CAT_FEATURES
from model.model_fn import GradeMLP, TabTransformer
from model.input_fn import make_mlp_loader, make_tab_loader
from model.evaluation import (
    eval_mlp,
    eval_tab_model,
    per_class_report,
    confusion_analysis,
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(data_dir, split):
    path = os.path.join(data_dir, split, "features.parquet")
    df   = pd.read_parquet(path)
    y    = df.pop(TARGET)
    return df, y


def prepare_tab_inputs(X_tr, X_te, ohe_cols_set, sparse_cols):
    """Fit LabelEncoders on the training split, then encode the test split.

    Vocab sizes are derived from training data to match the shapes used
    when the checkpoint was saved.
    """
    from sklearn.preprocessing import LabelEncoder
    cat_encoders = {}
    cat_vocab_sizes_list = []

    # Fit on TRAIN so vocab sizes match the saved checkpoint
    for col in CAT_FEATURES:
        ohe_prefix  = col + "_"
        ohe_for_col = [c for c in X_tr.columns if c.startswith(ohe_prefix)]
        cat_vals_tr = (
            X_tr[ohe_for_col].idxmax(axis=1).str.removeprefix(ohe_prefix)
            if ohe_for_col
            else pd.Series(["unknown"] * len(X_tr), index=X_tr.index)
        )
        le = LabelEncoder()
        le.fit(cat_vals_tr)
        cat_encoders[col] = le
        cat_vocab_sizes_list.append(len(le.classes_))

    # Encode TEST split using the train-fitted encoders
    cat_arr_cols = []
    for col in CAT_FEATURES:
        le = cat_encoders[col]
        ohe_prefix  = col + "_"
        ohe_for_col = [c for c in X_te.columns if c.startswith(ohe_prefix)]
        cat_vals = (
            X_te[ohe_for_col].idxmax(axis=1).str.removeprefix(ohe_prefix)
            if ohe_for_col
            else pd.Series(["unknown"] * len(X_te), index=X_te.index)
        )
        safe = set(le.classes_)
        cat_vals = cat_vals.apply(lambda v: v if v in safe else le.classes_[0])
        cat_arr_cols.append(le.transform(cat_vals).astype(np.int64))

    cat_arr = np.stack(cat_arr_cols, axis=1)
    num_sparse_features = [f for f in sparse_cols if f not in ohe_cols_set]
    num_arr = X_te[num_sparse_features].values.astype(np.float32)

    return cat_arr, num_arr, cat_vocab_sizes_list, num_sparse_features, cat_encoders


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm, grade_order, title, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=grade_order, yticklabels=grade_order,
                linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted Grade")
    ax.set_ylabel("True Grade")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved: {out_path}")


def plot_attention_heatmap(attn_matrix, cat_features, title, out_path):
    def _short(c):
        return (c.replace("Primary Property Type - Portfolio Manager-Calculated", "PPT-PMC")
                 .replace("Primary Property Type - Self Selected", "PPT-SS")
                 .replace("Metered Areas ", "Metered-")[:30])
    labels = [_short(c) for c in cat_features]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(attn_matrix, annot=True, fmt=".3f", cmap="YlOrRd",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, cbar_kws={"label": "Mean attention weight"})
    ax.set_title(title)
    ax.set_xlabel("Key (feature receiving attention)")
    ax.set_ylabel("Query (feature directing attention)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0,  fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Attention heatmap saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading train split from: {args.data_dir}/train/")
    X_tr, _       = load_split(args.data_dir, "train")
    X_tr = X_tr.astype(np.float32).fillna(0)

    print(f"Loading test split from: {args.data_dir}/test/")
    X_te, y_test = load_split(args.data_dir, "test")
    X_te = X_te.astype(np.float32).fillna(0)

    all_feature_cols = list(X_tr.columns)
    ohe_cols_set     = set(c for c in all_feature_cols
                           if any(c.startswith(cat + "_") for cat in CAT_FEATURES))
    sparse_cols      = [f for f in SPARSE_FEATURES if f in all_feature_cols]

    # ── Load model ────────────────────────────────────────────────────────────
    if args.model_type == "mlp":
        input_dim = args.input_dim if args.input_dim else len(sparse_cols)
        model = GradeMLP(input_dim)
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.to(device)

        Xte_ = X_te[sparse_cols] if input_dim == len(sparse_cols) else X_te
        result = eval_mlp(model, Xte_, y_test)
        y_pred   = result["_preds"]
        y_true   = result["_targets"]
        model_tag = os.path.splitext(os.path.basename(args.model_path))[0]

    elif args.model_type == "tab":
        cat_arr, num_arr, vocab_sizes, num_sparse, cat_encoders = \
            prepare_tab_inputs(X_tr, X_te, ohe_cols_set, sparse_cols)

        # Infer architecture from checkpoint (best-effort)
        ckpt = torch.load(args.model_path, map_location=device)
        # detect d_model from first embedding weight shape
        d_model = ckpt[list(ckpt.keys())[0]].shape[1]
        # detect n_layers from tf_layers count
        n_layers = sum(1 for k in ckpt if k.startswith("tf_layers.") and k.endswith(".attn.in_proj_weight"))
        # detect n_heads: not directly available; fall back to user arg
        n_heads = args.n_heads if args.n_heads else 4
        mlp_hidden = args.mlp_hidden if args.mlp_hidden else 256

        model = TabTransformer(
            cat_vocab_sizes=vocab_sizes,
            n_num=len(num_sparse),
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            mlp_hidden=mlp_hidden,
            dropout=0.0,   # eval mode; dropout inactive
        )
        model.load_state_dict(ckpt)
        model.to(device)

        te_loader = make_tab_loader(cat_arr, num_arr, y_test)
        result    = eval_tab_model(model, te_loader)
        y_pred    = result["_preds"]
        y_true    = result["_targets"]
        model_tag = os.path.splitext(os.path.basename(args.model_path))[0]

    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc    = result.get("Accuracy")    or result.get("accuracy")
    mac_f1 = result.get("Macro F1")   or result.get("macro_f1")
    wt_f1  = result.get("Weighted F1") or result.get("weighted_f1")
    print(f"\n{model_tag}  — Test set")
    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Macro F1   : {mac_f1:.4f}")
    print(f"  Weighted F1: {wt_f1:.4f}")

    # ── Classification report ─────────────────────────────────────────────────
    report = per_class_report(y_true, y_pred, GRADE_ORDER)
    print("\nPer-class report:")
    print(report)

    report_path = os.path.join(args.out_dir, f"{model_tag}_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"  Report saved: {report_path}")

    # ── Confusion analysis ────────────────────────────────────────────────────
    ca = confusion_analysis(y_true, y_pred, GRADE_ORDER)
    print(f"\nTotal errors  : {ca['total_errors']:,}")
    print(f"Adjacent errors: {ca['adj_errors']:,}  ({ca['adj_pct']:.1f}% of errors)")
    print("\nTop-10 error pairs (true → pred, count):")
    for true_g, pred_g, cnt in ca["error_pairs"][:10]:
        print(f"  {true_g} → {pred_g}: {cnt:,}")

    plot_confusion_matrix(
        ca["cm"], GRADE_ORDER,
        f"Confusion Matrix — {model_tag}",
        os.path.join(args.out_dir, f"{model_tag}_confusion_matrix.png"),
    )

    # ── Attention heatmap (TabTransformer only) ───────────────────────────────
    if args.model_type == "tab":
        cat_te_tensor = torch.from_numpy(cat_arr).long().to(device)
        attn_matrix   = model.get_attention_importance(cat_te_tensor)
        plot_attention_heatmap(
            attn_matrix, CAT_FEATURES,
            f"Last-Layer Mean Attention — {model_tag}",
            os.path.join(args.out_dir, f"{model_tag}_attention_heatmap.png"),
        )

    print("\nevaluate.py complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved model on the test set.")
    parser.add_argument("--model-path", required=True,         help="Path to .pt checkpoint file.")
    parser.add_argument("--model-type", required=True,         choices=["mlp", "tab"])
    parser.add_argument("--data-dir",   default="data",        help="Root data directory.")
    parser.add_argument("--out-dir",    default="experiments", help="Directory for saved plots/reports.")
    parser.add_argument("--input-dim",  default=None, type=int, help="(MLP) input feature dimension.")
    parser.add_argument("--n-heads",    default=None, type=int, help="(Tab) number of attention heads.")
    parser.add_argument("--mlp-hidden", default=None, type=int, help="(Tab) MLP hidden size.")
    args = parser.parse_args()
    main(args)
