"""
train.py
Main training entry point.

Trains three MLP ablation configs and five TabTransformer configs on the
processed dataset saved by build_dataset.py.  Results and model weights are
written to experiments/<run_name>/.

Usage
-----
    python train.py [--data-dir data] [--exp-dir experiments] [--run-name run_01]
                    [--device cpu|cuda] [--seed 42]
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from model.utils import SPARSE_FEATURES, TARGET, GRADE_ORDER, eval_sklearn_model
from model.input_fn import make_mlp_loader, make_tab_loader
from model.model_fn import GradeMLP, TabTransformer
from model.training import train_mlp, train_tab_model
from model.evaluation import eval_mlp, eval_tab_model

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

MLP_ABLATION_CONFIGS = [
    # (tag,              l1_lambda, use_sparse)
    ("MLP — Full",       0.0,       False),
    ("MLP — Sparse",     0.0,       True),
    ("MLP — Full + L1",  1e-4,      False),
]

TAB_HP_GRID = [
    {"tag": "TT-A", "n_heads": 2, "n_layers": 2, "d_model": 32, "mlp_hidden": 128, "dropout": 0.10},
    {"tag": "TT-B", "n_heads": 4, "n_layers": 2, "d_model": 32, "mlp_hidden": 128, "dropout": 0.10},
    {"tag": "TT-C", "n_heads": 4, "n_layers": 3, "d_model": 32, "mlp_hidden": 256, "dropout": 0.20},
    {"tag": "TT-D", "n_heads": 4, "n_layers": 2, "d_model": 64, "mlp_hidden": 256, "dropout": 0.10},
    {"tag": "TT-E", "n_heads": 8, "n_layers": 3, "d_model": 64, "mlp_hidden": 256, "dropout": 0.20},
]

CAT_FEATURES = [
    "Primary Property Type - Self Selected",
    "Primary Property Type - Portfolio Manager-Calculated",
    "Borough",
    "Construction Status",
    "Metered Areas (Energy)",
    "Metered Areas (Water)",
    "Calendar Year",
]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_split(data_dir: str, split: str):
    """Load a Parquet split produced by build_dataset.py."""
    path = os.path.join(data_dir, split, "features.parquet")
    df   = pd.read_parquet(path)
    y    = df.pop(TARGET)
    return df, y


def get_tab_arrays(X, cat_encoders, num_sparse_features, ohe_cols_set):
    """
    Integer-encode categorical columns and extract numeric sparse features
    for the TabTransformer input.

    Parameters
    ----------
    X               : full feature DataFrame (post-OHE)
    cat_encoders    : dict of {col: fitted LabelEncoder}
    num_sparse_features : list of numeric SPARSE_FEATURES
    ohe_cols_set    : set of OHE column names

    Returns
    -------
    cat_arr : int64 ndarray (N, n_cat)
    num_arr : float32 ndarray (N, n_num)
    """
    from sklearn.preprocessing import LabelEncoder
    cat_arr_cols = []
    for col in CAT_FEATURES:
        le = cat_encoders.get(col)
        if le is None:
            raise KeyError(f"No encoder found for '{col}'")
        # Reverse-engineer original category from OHE columns
        ohe_prefix = col + "_"
        ohe_for_col = [c for c in X.columns if c.startswith(ohe_prefix)]
        if ohe_for_col:
            # Reconstruct the categorical value from the OHE columns
            cat_vals = (
                X[ohe_for_col]
                .idxmax(axis=1)
                .str.removeprefix(ohe_prefix)
            )
        else:
            cat_vals = pd.Series(["unknown"] * len(X), index=X.index)
        safe_classes = set(le.classes_)
        cat_vals = cat_vals.apply(lambda v: v if v in safe_classes else le.classes_[0])
        cat_arr_cols.append(le.transform(cat_vals).astype(np.int64))
    cat_arr = np.stack(cat_arr_cols, axis=1)
    num_arr = X[num_sparse_features].values.astype(np.float32)
    return cat_arr, num_arr


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    run_dir = os.path.join(args.exp_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    device  = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading splits …")
    X_train, y_train = load_split(args.data_dir, "train")
    X_val,   y_val   = load_split(args.data_dir, "dev")
    X_test,  y_test  = load_split(args.data_dir, "test")

    all_feature_cols = list(X_train.columns)
    ohe_cols_set     = set(c for c in all_feature_cols
                           if any(c.startswith(cat + "_") for cat in CAT_FEATURES))

    X_tr = X_train.astype(np.float32).fillna(0)
    X_v  = X_val.astype(np.float32).fillna(0)
    X_te = X_test.astype(np.float32).fillna(0)

    sparse_cols = [f for f in SPARSE_FEATURES if f in all_feature_cols]

    print(f"  Train: {len(X_tr):,}  Dev: {len(X_v):,}  Test: {len(X_te):,}")
    print(f"  Full features: {X_tr.shape[1]}  |  Sparse features: {len(sparse_cols)}")

    all_results = []

    # ── Classical ML baselines (Task 3) ───────────────────────────────────────
    print("\n── Classical ML Baselines ────────────────────────────────────────")
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    import xgboost as xgb

    CLASSICAL_CONFIGS = [
        # (tag, model_factory, use_sparse)
        ("LR — Full",      lambda: LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                                                       random_state=args.seed), False),
        ("LR — Sparse",    lambda: LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                                                       random_state=args.seed), True),
        ("RF — Full",      lambda: RandomForestClassifier(n_estimators=300, max_depth=20,
                                                           min_samples_leaf=2, random_state=args.seed,
                                                           n_jobs=-1), False),
        ("RF — Sparse",    lambda: RandomForestClassifier(n_estimators=300, max_depth=20,
                                                           min_samples_leaf=2, random_state=args.seed,
                                                           n_jobs=-1), True),
        ("XGB — Full",     lambda: xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                                      subsample=0.8, colsample_bytree=0.8,
                                                      use_label_encoder=False, eval_metric="mlogloss",
                                                      random_state=args.seed, n_jobs=-1), False),
        ("XGB — Sparse",   lambda: xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                                      subsample=0.8, colsample_bytree=0.8,
                                                      use_label_encoder=False, eval_metric="mlogloss",
                                                      random_state=args.seed, n_jobs=-1), True),
    ]

    # sklearn models use the integer-encoded labels stored in the Parquet files directly
    y_tr_int = y_train.values if hasattr(y_train, "values") else np.array(y_train)
    y_v_int  = y_val.values   if hasattr(y_val,   "values") else np.array(y_val)
    y_te_int = y_test.values  if hasattr(y_test,  "values") else np.array(y_test)

    for tag, factory, use_sparse in CLASSICAL_CONFIGS:
        Xtr_ = X_tr[sparse_cols] if use_sparse else X_tr
        Xte_ = X_te[sparse_cols] if use_sparse else X_te
        print(f"\n{tag}  (d={Xtr_.shape[1]})")
        t0    = time.time()
        clf   = factory()
        clf.fit(Xtr_, y_tr_int)
        elapsed = time.time() - t0
        m     = eval_sklearn_model(clf, Xte_, y_te_int)
        print(f"  Test — acc={m['Accuracy']:.4f}  macro_F1={m['Macro F1']:.4f}  "
              f"wt_F1={m['Weighted F1']:.4f}  ({elapsed:.1f}s)")
        all_results.append({
            "Model":       tag,
            "Accuracy":    m["Accuracy"],
            "Macro F1":    m["Macro F1"],
            "Weighted F1": m["Weighted F1"],
        })

    # ── MLP ablation ──────────────────────────────────────────────────────────
    print("\n── MLP Ablation ──────────────────────────────────────────────────")
    for tag, l1_lam, use_sparse in MLP_ABLATION_CONFIGS:
        Xtr_ = X_tr[sparse_cols] if use_sparse else X_tr
        Xv_  = X_v[sparse_cols]  if use_sparse else X_v
        Xte_ = X_te[sparse_cols] if use_sparse else X_te
        input_dim = Xtr_.shape[1]

        print(f"\n{tag}  (d={input_dim}, λ={l1_lam})")
        t0 = time.time()
        model, history = train_mlp(
            Xtr_, Xv_, y_train, y_val,
            input_dim=input_dim,
            l1_lambda=l1_lam,
            max_epochs=150,
            patience=15,
            seed=args.seed,
            verbose=True,
        )
        elapsed = time.time() - t0
        test_m  = eval_mlp(model, Xte_, y_test)

        print(f"  Test — acc={test_m['Accuracy']:.4f}  macro_F1={test_m['Macro F1']:.4f}  "
              f"wt_F1={test_m['Weighted F1']:.4f}  ({elapsed:.1f}s)")

        # Save model
        safe_tag = tag.replace(" ", "_").replace("—", "-")
        torch.save(model.state_dict(), os.path.join(run_dir, f"{safe_tag}.pt"))

        all_results.append({
            "Model":       tag,
            "Accuracy":    test_m["Accuracy"],
            "Macro F1":    test_m["Macro F1"],
            "Weighted F1": test_m["Weighted F1"],
        })

    # ── TabTransformer ────────────────────────────────────────────────────────
    print("\n── TabTransformer ────────────────────────────────────────────────")

    # Build integer-encoded cat arrays using LabelEncoder
    from sklearn.preprocessing import LabelEncoder
    cat_encoders         = {}
    cat_vocab_sizes_list = []

    # Fit LabelEncoder on train set (reconstruct from OHE)
    for col in CAT_FEATURES:
        ohe_prefix  = col + "_"
        ohe_for_col = [c for c in X_tr.columns if c.startswith(ohe_prefix)]
        if ohe_for_col:
            cat_vals_tr = (
                X_tr[ohe_for_col]
                .idxmax(axis=1)
                .str.removeprefix(ohe_prefix)
            )
        else:
            cat_vals_tr = pd.Series(["unknown"] * len(X_tr), index=X_tr.index)
        le = LabelEncoder()
        le.fit(cat_vals_tr)
        cat_encoders[col]    = le
        cat_vocab_sizes_list.append(len(le.classes_))

    num_sparse_features = [f for f in SPARSE_FEATURES if f not in ohe_cols_set]

    def _get_cat(X):
        cols = []
        for col in CAT_FEATURES:
            le = cat_encoders[col]
            ohe_prefix  = col + "_"
            ohe_for_col = [c for c in X.columns if c.startswith(ohe_prefix)]
            if ohe_for_col:
                cat_vals = X[ohe_for_col].idxmax(axis=1).str.removeprefix(ohe_prefix)
            else:
                cat_vals = pd.Series(["unknown"] * len(X), index=X.index)
            safe = set(le.classes_)
            cat_vals = cat_vals.apply(lambda v: v if v in safe else le.classes_[0])
            cols.append(le.transform(cat_vals).astype(np.int64))
        return np.stack(cols, axis=1)

    cat_tr  = _get_cat(X_tr)
    cat_v   = _get_cat(X_v)
    cat_te  = _get_cat(X_te)
    num_tr  = X_tr[num_sparse_features].values.astype(np.float32)
    num_v   = X_v[num_sparse_features].values.astype(np.float32)
    num_te  = X_te[num_sparse_features].values.astype(np.float32)

    tr_loader = make_tab_loader(cat_tr, num_tr, y_train, shuffle=True)
    v_loader  = make_tab_loader(cat_v,  num_v,  y_val)
    te_loader = make_tab_loader(cat_te, num_te, y_test)

    N_NUM = len(num_sparse_features)

    for hp in TAB_HP_GRID:
        tag = hp["tag"]
        torch.manual_seed(args.seed)
        model = TabTransformer(
            cat_vocab_sizes=cat_vocab_sizes_list,
            n_num=N_NUM,
            d_model=hp["d_model"],
            n_heads=hp["n_heads"],
            n_layers=hp["n_layers"],
            mlp_hidden=hp["mlp_hidden"],
            dropout=hp["dropout"],
        )
        print(f"\n{tag}  ({hp})")
        t0 = time.time()
        hist, best_val_f1 = train_tab_model(
            model, tr_loader, v_loader,
            max_epochs=80, patience=10,
        )
        elapsed   = time.time() - t0
        test_m    = eval_tab_model(model, te_loader)

        print(f"  val_F1={best_val_f1:.4f}  test_acc={test_m['accuracy']:.4f}  "
              f"macro_F1={test_m['macro_f1']:.4f}  ({elapsed:.1f}s)")

        torch.save(model.state_dict(), os.path.join(run_dir, f"{tag}.pt"))

        all_results.append({
            "Model":       tag,
            "Accuracy":    test_m["accuracy"],
            "Macro F1":    test_m["macro_f1"],
            "Weighted F1": test_m["weighted_f1"],
        })

    # ── Save results ──────────────────────────────────────────────────────────
    results_path = os.path.join(run_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    summary = pd.DataFrame(all_results).set_index("Model").sort_values("Macro F1", ascending=False)
    print("\n" + "=" * 60)
    print("FINAL RESULTS (test set, sorted by Macro F1)")
    print("=" * 60)
    print(summary.to_string())
    print(f"\nResults saved to: {results_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MLP and TabTransformer on LL84 data.")
    parser.add_argument("--data-dir", default="data",        help="Root data directory.")
    parser.add_argument("--exp-dir",  default="experiments", help="Root experiments directory.")
    parser.add_argument("--run-name", default="run_01",      help="Experiment run name.")
    parser.add_argument("--device",   default="cpu",         choices=["cpu", "cuda"])
    parser.add_argument("--seed",     default=42, type=int)
    args = parser.parse_args()
    main(args)
