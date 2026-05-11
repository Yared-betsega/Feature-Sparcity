# Classifying NYC Building Energy Efficiency Grades
### via Sparse Feature Selection and Neural Networks

**CISC-5800-L01 — Machine Learning, Spring 2026**  
Fordham University — Department of Computer Science  
Source code: [github.com/Yared-betsega/Feature-Sparcity](https://github.com/Yared-betsega/Feature-Sparcity)

---

## Setup

```bash
git clone https://github.com/Yared-betsega/Feature-Sparcity.git
cd Feature-Sparcity

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the raw dataset CSV in the project root:
```
NYC_Building_Energy_and_Water_Data_Disclosure_for_Local_Law_84_2023_to_Present_(Data_for_Calendar_Year_2022-Present)_20260501.csv
```

---

## Option A — Notebook (recommended)

All six pipeline stages are implemented and pre-executed in `main.ipynb`.

```bash
source venv/bin/activate
jupyter lab main.ipynb
```

Run all cells top-to-bottom to reproduce every result, figure, and the final narrative report.

---

## Option B — Modular scripts

### 1. Build the dataset
```bash
python build_dataset.py
```
Saves stratified Parquet splits to `data/train/`, `data/dev/`, `data/test/`.

### 2. Train all models
```bash
python train.py --run-name run_01
```
Saves model checkpoints and `results.json` to `experiments/run_01/`.

### 3. Evaluate a specific model
```bash
# Best TabTransformer (TT-E)
python evaluate.py \
    --model-path experiments/run_01/TT-E.pt \
    --model-type tab \
    --out-dir experiments/run_01 \
    --n-heads 8 --mlp-hidden 256

# Best MLP
python evaluate.py \
    --model-path experiments/run_01/MLP_-_Full.pt \
    --model-type mlp \
    --out-dir experiments/run_01 \
    --input-dim 128
```

### 4. Generate unified leaderboard
```bash
python synthesize_results.py --out results_summary.md
```

### 5. Hyperparameter search (optional)
```bash
python search_hyperparams.py --model tab --run-name hp_tab_01
```

