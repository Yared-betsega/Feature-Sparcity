"""
build_dataset.py
Build and persist the processed NYC LL84 dataset.

Pipeline
--------
1. Load raw CSV  →  construct Grade labels
2. Select features (NUM_FEATURES + CAT_FEATURES)
3. Add binary missingness-indicator flags  (>1 % missing)
4. Impute  (numeric → median, categorical → mode)
5. Log1p-transform right-skewed numeric columns
6. One-hot encode categorical features
7. StandardScale numeric features
8. Stratified 70 / 15 / 15 train / dev / test split
9. Save splits as Parquet files under  data/{train,dev,test}/

Usage
-----
    python build_dataset.py [--csv PATH] [--out-dir data]
"""

import argparse
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model.utils import (
    NUM_FEATURES,
    CAT_FEATURES,
    LOG_TRANSFORM_COLS,
    TARGET,
    GRADE_ORDER,
    grade_to_int,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CSV_DEFAULT = (
    "NYC_Building_Energy_and_Water_Data_Disclosure_for_Local_Law_84_2023_to_Present_"
    "(Data_for_Calendar_Year_2022-Present)_20260501.csv"
)

DATASET_URL = (
    "https://data.cityofnewyork.us/api/views/5zyy-y8am/rows.csv?accessType=DOWNLOAD"
)


def fetch_dataset_if_missing(csv_path: str = CSV_DEFAULT) -> None:
    """Download the NYC LL84 CSV from NYC Open Data if it is not already present."""
    if os.path.isfile(csv_path):
        return
    print(f"Dataset not found at '{csv_path}'.")
    print(f"Downloading from NYC Open Data (~150 MB)…")
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    urllib.request.urlretrieve(DATASET_URL, csv_path)
    print(f"Download complete → {os.path.abspath(csv_path)}")



def score_to_grade(score) -> str:
    """Map a numeric ENERGY STAR Score to an NYC LL33 letter grade."""
    if pd.isna(score):
        return np.nan
    s = float(score)
    if 85 <= s <= 100:
        return "A"
    elif 70 <= s <= 84:
        return "B"
    elif 55 <= s <= 69:
        return "C"
    elif 40 <= s <= 54:
        return "D"
    elif 1 <= s <= 39:
        return "F"
    return np.nan


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_dataset(csv_path: str, out_dir: str = "data") -> None:
    print(f"Loading CSV: {csv_path}")
    raw_df = pd.read_csv(
        csv_path,
        low_memory=False,
        na_values=["Not Available", "N/A", "", " "],
        keep_default_na=True,
    )
    print(f"  Raw shape: {raw_df.shape}")

    # ── 1. Label construction ─────────────────────────────────────────────────
    raw_df["ENERGY STAR Score"] = pd.to_numeric(raw_df["ENERGY STAR Score"], errors="coerce")
    raw_df["Grade"] = raw_df["ENERGY STAR Score"].apply(score_to_grade)
    df = raw_df[raw_df["Grade"].notna()].copy()
    df["Grade"] = df["Grade"].astype("category")
    print(f"  Labeled rows: {len(df):,}")

    # ── 2. Feature selection ──────────────────────────────────────────────────
    feat_cols = NUM_FEATURES + CAT_FEATURES
    df_work   = df[feat_cols + [TARGET]].copy()

    # ── 3. Missingness-indicator flags ────────────────────────────────────────
    flag_cols_added = []
    for col in feat_cols:
        if df_work[col].isnull().mean() > 0.01:
            df_work[f"missing_{col}"] = df_work[col].isnull().astype(np.int8)
            flag_cols_added.append(f"missing_{col}")
    print(f"  Missingness flags added: {len(flag_cols_added)}")

    # ── 4. Imputation ─────────────────────────────────────────────────────────
    for col in NUM_FEATURES:
        if df_work[col].isnull().any():
            df_work[col] = df_work[col].fillna(df_work[col].median())
    for col in CAT_FEATURES:
        if df_work[col].isnull().any():
            df_work[col] = df_work[col].fillna(df_work[col].mode()[0])

    # ── 5. Log1p-transform ────────────────────────────────────────────────────
    df_work_clean = df_work.copy()
    for col in NUM_FEATURES:
        df_work_clean[col] = pd.to_numeric(df_work_clean[col], errors="coerce")
        if df_work_clean[col].isnull().any():
            df_work_clean[col] = df_work_clean[col].fillna(df_work_clean[col].median())

    df_transformed = df_work_clean.copy()
    for col in LOG_TRANSFORM_COLS:
        df_transformed[col] = np.log1p(df_transformed[col].clip(lower=0))

    # ── 6. One-hot encode ─────────────────────────────────────────────────────
    df_encoded = pd.get_dummies(
        df_transformed,
        columns=CAT_FEATURES,
        drop_first=False,
        dtype=np.float32,
    )

    all_feature_cols = [c for c in df_encoded.columns if c != TARGET]
    scale_cols       = NUM_FEATURES

    # ── 7. StandardScale numeric ──────────────────────────────────────────────
    scaler = StandardScaler()
    df_encoded[scale_cols] = scaler.fit_transform(df_encoded[scale_cols])

    # ── 8. Encode labels ──────────────────────────────────────────────────────
    X      = df_encoded[all_feature_cols]
    y_int  = df_encoded[TARGET].map(grade_to_int)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y_int, test_size=0.15, stratify=y_int, random_state=42,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=0.15 / 0.85,
        stratify=y_trainval,
        random_state=42,
    )

    print(
        f"  Split sizes — train: {len(X_train):,}  "
        f"dev: {len(X_val):,}  test: {len(X_test):,}"
    )

    # ── 9. Persist ────────────────────────────────────────────────────────────
    splits = {
        "train": (X_train, y_train),
        "dev":   (X_val,   y_val),
        "test":  (X_test,  y_test),
    }
    for split_name, (Xs, ys) in splits.items():
        dst_dir  = os.path.join(out_dir, split_name)
        os.makedirs(dst_dir, exist_ok=True)
        Xs_out   = Xs.copy()
        Xs_out[TARGET] = ys.values
        path = os.path.join(dst_dir, "features.parquet")
        Xs_out.to_parquet(path, index=True)
        print(f"  Saved {split_name:5s}: {path}  ({Xs_out.shape})")

    print("build_dataset.py complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and save processed dataset splits.")
    parser.add_argument("--csv",     default=CSV_DEFAULT, help="Path to raw CSV file.")
    parser.add_argument("--out-dir", default="data",       help="Root output directory.")
    args = parser.parse_args()
    fetch_dataset_if_missing(args.csv)
    build_dataset(csv_path=args.csv, out_dir=args.out_dir)
