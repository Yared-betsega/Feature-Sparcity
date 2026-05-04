# Classifying NYC Building Energy Efficiency Grades
### via Sparse Feature Selection and Neural Networks

**CISC-5800-L01 — Machine Learning, Spring 2026**  
Fordham University — Department of Computer Science

---

## Project Overview

This project builds a machine learning pipeline to classify NYC buildings into their official
energy efficiency letter grades (A–F) using the NYC LL84 Building Energy Disclosure dataset.
The pipeline progresses through six tasks:

| Task | Description |
|------|-------------|
| 1 | Data preprocessing, label construction, stratified splits |
| 2 | Sparse feature selection (Lasso / MI / XGBoost consensus) |
| 3 | Classical ML baselines (LR, RF, XGBoost) — full vs. sparse |
| 4 | MLP with L1 input regularization — ablation study |
| 5 | TabTransformer with attention-derived feature importance |
| 6 | Unified evaluation, interpretability report, final results |

---

## Requirements

```bash
# Python 3.12 recommended
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # or install manually:
pip install pandas numpy scikit-learn xgboost torch matplotlib seaborn scipy pyarrow tabulate
```

Place the raw dataset CSV in the project root:
```
NYC_Building_Energy_and_Water_Data_Disclosure_for_Local_Law_84_2023_to_Present_(Data_for_Calendar_Year_2022-Present)_20260501.csv
```

---

## Option A — Run everything in the Notebook (recommended)

All six tasks are implemented and pre-executed in `main.ipynb`.
Open it in VS Code or JupyterLab and run all cells top-to-bottom:

```bash
source venv/bin/activate
jupyter lab main.ipynb
```

Or re-execute headlessly:

```bash
source venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 main.ipynb
```

The notebook produces all Task 6 outputs inline:
- Unified model comparison table and bar chart
- Sparse feature importance report (η² + TabTransformer attention)
- Per-class confusion matrices and grade-boundary error analysis
- Borough-level grade distribution heatmap and stacked bar chart
- MLP and TabTransformer training curves
- Final narrative report (last markdown cell)

---

## Option B — Run as Python scripts

### Step 1 — Build the dataset  *(Task 1)*

Preprocesses the raw CSV and saves stratified Parquet splits to `data/`.

```bash
python build_dataset.py
# or specify a custom path:
python build_dataset.py --csv path/to/your.csv --out-dir data
```

Output:
```
data/train/features.parquet   (~51,000 rows)
data/dev/features.parquet     (~11,000 rows)
data/test/features.parquet    (~11,000 rows)
```

The pipeline applies:
- Grade label construction from ENERGY STAR Score (A: 85-100, B: 70-84, C: 55-69, D: 40-54, F: 1-39)
- Missingness-indicator flags (>1% missing columns)
- Median/mode imputation
- log1p transform on skewed energy/GHG/water columns
- One-hot encoding of categorical features
- StandardScaler normalization of numeric features
- 70/15/15 stratified split

---

### Step 2 — Train all models  *(Tasks 3, 4, 5)*

Trains the 3 MLP ablation configs and 5 TabTransformer configs.
Saves model weights and a `results.json` to `experiments/run_01/`.

```bash
python train.py
# options:
python train.py --data-dir data --exp-dir experiments --run-name run_01 --device cpu --seed 42
```

Output per run:
```
experiments/run_01/
    MLP-Full.pt
    MLP-Sparse.pt
    MLP-Full-L1.pt
    TT-A.pt  TT-B.pt  TT-C.pt  TT-D.pt  TT-E.pt
    results.json
```

---

### Step 3 — Hyperparameter search  *(Tasks 4 & 5, extended)*

Runs a broader HP grid over MLP and/or TabTransformer configs.

```bash
# Search all models
python search_hyperparams.py

# Search only TabTransformer
python search_hyperparams.py --model tab --run-name hp_tab_01

# Search only MLP
python search_hyperparams.py --model mlp --run-name hp_mlp_01
```

Output:
```
experiments/hp_search_01/hp_search.json
```

---

### Step 4 — Evaluate a specific model  *(Task 6)*

Load a saved checkpoint and produce the full Task 6 evaluation outputs:
classification report, confusion matrix PNG, error analysis, and (for
TabTransformer) the attention importance heatmap.

```bash
# Evaluate best TabTransformer (TT-E)
python evaluate.py \
    --model-path experiments/run_01/TT-E.pt \
    --model-type tab \
    --data-dir data \
    --out-dir experiments/run_01 \
    --n-heads 8 \
    --mlp-hidden 256

# Evaluate MLP — Full
python evaluate.py \
    --model-path experiments/run_01/MLP-Full.pt \
    --model-type mlp \
    --data-dir data \
    --out-dir experiments/run_01 \
    --input-dim 128
```

Output files saved to `--out-dir`:
```
TT-E_classification_report.txt
TT-E_confusion_matrix.png
TT-E_attention_heatmap.png
```

---

### Step 5 — Synthesize all results  *(Task 6 — leaderboard)*

Reads all `results.json` / `hp_search.json` files across every run folder
and prints a unified ranked leaderboard, then saves a Markdown summary.

```bash
python synthesize_results.py
# options:
python synthesize_results.py --exp-dir experiments --out results_summary.md
```

This produces `results_summary.md` with the full model comparison table —
the primary Task 6 deliverable.

---

## Task 6 — Getting the Complete Evaluation

Task 6 combines outputs from the steps above. To reproduce everything:

```bash
# 1. Build data (if not already done)
python build_dataset.py

# 2. Train all models
python train.py --run-name run_final

# 3. Evaluate best TabTransformer (TT-E, best overall: macro F1 = 0.9768)
python evaluate.py \
    --model-path experiments/run_final/TT-E.pt \
    --model-type tab \
    --out-dir experiments/run_final \
    --n-heads 8 --mlp-hidden 256

# 4. Evaluate best MLP (MLP — Full, macro F1 = 0.9522)
python evaluate.py \
    --model-path experiments/run_final/MLP_-_Full.pt \
    --model-type mlp \
    --out-dir experiments/run_final \
    --input-dim 128

# 5. Generate unified leaderboard
python synthesize_results.py --out results_summary.md
```

### Task 6 Key Results (from notebook)

| Rank | Model | Macro F1 |
|------|-------|----------|
| 1 | TabTransformer TT-E | **0.9768** |
| 2 | TabTransformer TT-D | 0.9738 |
| 3 | TabTransformer TT-C | 0.9711 |
| 4 | XGBoost — Sparse    | 0.9594 |
| 5 | MLP — Full          | 0.9522 |
| 6 | RF — Sparse         | 0.9303 |
| 7 | LR — Full           | 0.8706 |

**Sparse feature insights (Task 6.2):**
- Top predictor: Total GHG Emissions Intensity (η² = 0.46)
- Site EUI, Weather-Normalized EUI, Source EUI all η² ≥ 0.37
- Borough and property-type OHE tokens receive ~0.14 attention weight each

**Per-class error analysis (Task 6.3):**
- Grade A and F are easiest (>99% recall for TT-E)
- Grade C is hardest — sits at two adjacent grade boundaries (B/C and C/D)
- >90% of all misclassifications are at adjacent grade boundaries

**Borough findings (Task 6.4):**
- Bronx has the highest D+F share (41.8%) and fewest A-grade buildings (24%)
- Manhattan, Staten Island, Queens, Brooklyn cluster around 28–30% Grade A

---

## Project Structure

```
final_project/
├── data/
│   ├── train/          ← Parquet splits (after build_dataset.py)
│   ├── dev/
│   └── test/
├── experiments/        ← Model checkpoints + results per run
├── model/
│   ├── input_fn.py     ← Tensor/DataLoader builders
│   ├── model_fn.py     ← GradeMLP + TabTransformer architectures
│   ├── utils.py        ← Constants (GRADE_ORDER, SPARSE_FEATURES, …)
│   ├── training.py     ← Training loops with early stopping
│   └── evaluation.py   ← Metrics (accuracy, macro F1, confusion analysis)
├── build_dataset.py    ← Task 1: preprocessing pipeline
├── train.py            ← Tasks 3–5: main training script
├── search_hyperparams.py ← Extended HP search
├── synthesize_results.py ← Task 6: unified leaderboard
├── evaluate.py         ← Task 6: per-model evaluation + plots
├── main.ipynb          ← Full pipeline notebook (all 6 tasks, pre-run)
└── README.md
```

---

## References

- Huang et al. (2020). *TabTransformer: Tabular Data Modeling Using Contextual Embeddings.* arXiv:2012.06678.
- Chen & Guestrin (2016). *XGBoost: A Scalable Tree Boosting System.* KDD 2016.
- Tibshirani (1996). *Regression Shrinkage and Selection via the Lasso.* JRSS-B.
- NYC Open Data. *NYC Building Energy and Water Data Disclosure for Local Law 84.*
- US EPA. *ENERGY STAR Score for Buildings.*
