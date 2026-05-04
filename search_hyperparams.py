"""
search_hyperparams.py
Grid search over MLP and TabTransformer hyperparameters.

Writes per-run JSON results into  experiments/<run_name>/hp_search.json
so that synthesize_results.py can rank configurations.

Usage
-----
    python search_hyperparams.py [--data-dir data] [--exp-dir experiments]
                                 [--run-name hp_search_01] [--model {mlp,tab,all}]
                                 [--device cpu|cuda] [--seed 42]
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from model.utils import SPARSE_FEATURES, TARGET
from model.input_fn import make_mlp_loader, make_tab_loader
from model.model_fn import GradeMLP, TabTransformer
from model.training import train_mlp, train_tab_model
from model.evaluation import eval_mlp, eval_tab_model

# ---------------------------------------------------------------------------
# Hyperparameter grids
# ---------------------------------------------------------------------------

MLP_HP_GRID = [
    # (tag,           input_type, l1_lambda, lr,    wd,   max_ep, patience)
    ("MLP-Full",      "full",     0.0,       1e-3,  1e-4, 150,    15),
    ("MLP-Sparse",    "sparse",   0.0,       1e-3,  1e-4, 150,    15),
    ("MLP-Full-L1",   "full",     1e-4,      1e-3,  1e-4, 150,    15),
    ("MLP-Full-L1h",  "full",     5e-4,      1e-3,  1e-4, 150,    15),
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
# Data loading
# ---------------------------------------------------------------------------

def load_split(data_dir, split):
    path = os.path.join(data_dir, split, "features.parquet")
    df   = pd.read_parquet(path)
    y    = df.pop(TARGET)
    return df, y


# ---------------------------------------------------------------------------
# MLP search
# ---------------------------------------------------------------------------

def run_mlp_search(X_tr, X_v, X_te, y_train, y_val, y_test,
                   sparse_cols, seed, run_dir):
    results = []
    for tag, itype, l1, lr, wd, maxep, pat in MLP_HP_GRID:
        Xtr_ = X_tr[sparse_cols] if itype == "sparse" else X_tr
        Xv_  = X_v[sparse_cols]  if itype == "sparse" else X_v
        Xte_ = X_te[sparse_cols] if itype == "sparse" else X_te
        input_dim = Xtr_.shape[1]

        print(f"\n  [{tag}]  d={input_dim}  λ={l1}  lr={lr}")
        t0 = time.time()
        model, hist = train_mlp(
            Xtr_, Xv_, y_train, y_val,
            input_dim=input_dim,
            l1_lambda=l1,
            lr=lr,
            weight_decay=wd,
            max_epochs=maxep,
            patience=pat,
            seed=seed,
            verbose=False,
        )
        elapsed = time.time() - t0
        m = eval_mlp(model, Xte_, y_test)

        row = {
            "tag": tag, "type": "MLP", "input": itype,
            "l1_lambda": l1, "lr": lr, "weight_decay": wd,
            "val_macro_f1":   hist["best_val_f1"],
            "test_accuracy":  m["Accuracy"],
            "test_macro_f1":  m["Macro F1"],
            "test_weighted_f1": m["Weighted F1"],
            "epochs": hist["epochs_trained"],
            "time_s": round(elapsed, 1),
        }
        results.append(row)
        print(f"    val_F1={hist['best_val_f1']:.4f}  test_macro_F1={m['Macro F1']:.4f}  ({elapsed:.1f}s)")

        safe = tag.replace(" ", "_")
        torch.save(model.state_dict(), os.path.join(run_dir, f"{safe}.pt"))
    return results


# ---------------------------------------------------------------------------
# TabTransformer search
# ---------------------------------------------------------------------------

def run_tab_search(cat_tr, num_tr, cat_v, num_v, cat_te, num_te,
                   y_train, y_val, y_test,
                   cat_vocab_sizes_list, run_dir, seed):
    tr_loader = make_tab_loader(cat_tr, num_tr, y_train, shuffle=True)
    v_loader  = make_tab_loader(cat_v,  num_v,  y_val)
    te_loader = make_tab_loader(cat_te, num_te, y_test)
    N_NUM     = num_tr.shape[1]

    results = []
    for hp in TAB_HP_GRID:
        tag = hp["tag"]
        torch.manual_seed(seed)
        model = TabTransformer(
            cat_vocab_sizes=cat_vocab_sizes_list,
            n_num=N_NUM,
            d_model=hp["d_model"],
            n_heads=hp["n_heads"],
            n_layers=hp["n_layers"],
            mlp_hidden=hp["mlp_hidden"],
            dropout=hp["dropout"],
        )
        print(f"\n  [{tag}]  {hp}")
        t0 = time.time()
        hist, best_val_f1 = train_tab_model(
            model, tr_loader, v_loader, max_epochs=80, patience=10,
        )
        elapsed = time.time() - t0
        m = eval_tab_model(model, te_loader)

        row = {**hp,
               "type": "TabTransformer",
               "val_macro_f1":      round(best_val_f1, 4),
               "test_accuracy":     m["accuracy"],
               "test_macro_f1":     m["macro_f1"],
               "test_weighted_f1":  m["weighted_f1"],
               "epochs":            len(hist["val_f1"]),
               "time_s":            round(elapsed, 1),
               }
        results.append(row)
        print(f"    val_F1={best_val_f1:.4f}  test_macro_F1={m['macro_f1']:.4f}  ({elapsed:.1f}s)")
        torch.save(model.state_dict(), os.path.join(run_dir, f"{tag}.pt"))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    run_dir = os.path.join(args.exp_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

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

    all_results = []

    # ── MLP search ────────────────────────────────────────────────────────────
    if args.model in ("mlp", "all"):
        print("\n══ MLP Hyperparameter Search ══════════════════════════════════")
        mlp_res = run_mlp_search(
            X_tr, X_v, X_te, y_train, y_val, y_test, sparse_cols, args.seed, run_dir
        )
        all_results.extend(mlp_res)

    # ── TabTransformer search ──────────────────────────────────────────────────
    if args.model in ("tab", "all"):
        print("\n══ TabTransformer Hyperparameter Search ═══════════════════════")
        from sklearn.preprocessing import LabelEncoder
        cat_encoders         = {}
        cat_vocab_sizes_list = []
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
            cat_encoders[col]    = le
            cat_vocab_sizes_list.append(len(le.classes_))

        num_sparse_features = [f for f in SPARSE_FEATURES if f not in ohe_cols_set]

        def _get_cat(X):
            cols = []
            for col in CAT_FEATURES:
                le = cat_encoders[col]
                ohe_prefix  = col + "_"
                ohe_for_col = [c for c in X.columns if c.startswith(ohe_prefix)]
                cat_vals = (
                    X[ohe_for_col].idxmax(axis=1).str.removeprefix(ohe_prefix)
                    if ohe_for_col
                    else pd.Series(["unknown"] * len(X), index=X.index)
                )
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

        tab_res = run_tab_search(
            cat_tr, num_tr, cat_v, num_v, cat_te, num_te,
            y_train, y_val, y_test, cat_vocab_sizes_list, run_dir, args.seed,
        )
        all_results.extend(tab_res)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(run_dir, "hp_search.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    summary = (
        pd.DataFrame(all_results)
        .sort_values("test_macro_f1", ascending=False)
        [["tag", "type", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_weighted_f1"]]
    )
    print("\n" + "=" * 70)
    print("HP SEARCH RESULTS (sorted by test macro F1)")
    print("=" * 70)
    print(summary.to_string(index=False))
    print(f"\nSaved: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter search for MLP / TabTransformer.")
    parser.add_argument("--data-dir", default="data",          help="Root data directory.")
    parser.add_argument("--exp-dir",  default="experiments",   help="Root experiments directory.")
    parser.add_argument("--run-name", default="hp_search_01",  help="Experiment run sub-folder name.")
    parser.add_argument("--model",    default="all",           choices=["mlp", "tab", "all"])
    parser.add_argument("--device",   default="cpu",           choices=["cpu", "cuda"])
    parser.add_argument("--seed",     default=42, type=int)
    args = parser.parse_args()
    main(args)
