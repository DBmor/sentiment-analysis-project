# Sentiment Analysis Project (3-Class)

Simple sentiment analysis project comparing:
- Traditional ML (TF-IDF/BoW + linear models)
- Deep Learning (BiLSTM, PyTorch)
- Transformer (DistilBERT, Hugging Face) — script provided (training skipped on this run due to CPU/time)

Labels:
- `0` = Negative
- `1` = Neutral
- `2` = Positive

## Project structure

```text
sentiment-analysis-project/
  data/
    product_dataset.csv        # local dataset used in this run
    train.csv / val.csv / test.csv
  notebooks/
    data_analysis.ipynb
    traditional_ml.ipynb
    deep_learning.ipynb
    transformer_model.ipynb
  src/
    utils.py
    preprocessing.py
    train_ml.py
    train_dl.py
    train_transformer.py
    evaluate.py
  models/
  reports/
  requirements.txt
  README.md
```

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run order (from project root)

```powershell
.\venv\Scripts\python.exe -m src.preprocessing
.\venv\Scripts\python.exe -m src.train_ml
.\venv\Scripts\python.exe -m src.train_dl
.\venv\Scripts\python.exe -m src.train_transformer   # optional / GPU recommended
.\venv\Scripts\python.exe -m src.evaluate              # RUN ONCE (final test evaluation)
```

## Dataset

### Used in this run (local)
- File: `data/product_dataset.csv`
- Columns: `Text`, `Label` (`Negative`, `Neutral`, `Positive`)
- Total rows: 2999
- Split (stratified, seed=42): train 2099 / val 450 / test 450

### Fallback supported by code
- Hugging Face: `Yelp/yelp_review_full` (1–5 stars)
- Label mapping policy:
  - 1–2 stars -> Negative (0)
  - 3 stars   -> Neutral (1)
  - 4–5 stars -> Positive (2)

## Data preprocessing / leakage prevention

- `fix_text()`: light clean (collapse whitespace / fix literal `\n`) for transformer input.
- `clean_text()`: lowercase, remove URLs/special chars, keep `! ? '`, collapse whitespace.
- Stop words kept on purpose (`not`, `never`, `but` matter for sentiment). No stemming/lemmatization.
- Yelp fallback removes empty/exact/near-duplicates and removes train-test overlaps before splitting.
- **Limitation (important):** `product_dataset.csv` is small and template/repetitive. We kept rows to have enough data for quick training, so train/val/test can contain very similar patterns. This likely inflates scores and does not represent real-world performance.

## Methodology (validation-only tuning)

- Fixed seed: `42`.
- Test set was **not used for tuning/model selection**.
- Model selection used **validation macro-F1**.
- `src/evaluate.py` was run once for final test evaluation.
- Experiments logged to `reports/experiments.csv`.

## Models

### Traditional ML (`src/train_ml.py`)
- BoW + TF-IDF, ngrams (1,1)/(1,2), max_features 5000/20000
- Logistic Regression, LinearSVC, MultinomialNB
- 1 RandomForest comparison, 1 chi2 feature-selection run
- C tuning on best config (validation only)

### Deep Learning (`src/train_dl.py`)
- PyTorch BiLSTM: Embedding -> BiLSTM -> max-pool -> Dropout -> Linear
- Class-weighted CrossEntropyLoss, Adam, gradient clipping, early stopping (val macro-F1)
- Experiments (one change at a time): emb_dim 200, max_len 100, dropout 0.3, weight_decay 1e-5, lr 3e-4

### Transformer (`src/train_transformer.py`)
- `distilbert-base-uncased` (Hugging Face), script provided
- Designed to train on a documented random subset (up to 5000 rows), 2 epochs
- **Not run in this machine session** (skipped due to CPU/time; environment also had numpy/tensorflow conflict outside venv)

## Results (from generated reports)

### Final test comparison (`reports/final_comparison.csv`)

| Model | Accuracy | Macro F1 | F1 Negative | F1 Neutral | F1 Positive | Inference (s) | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| ML (TF-IDF/BoW LogReg best) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.054 | 606 |
| BiLSTM (best) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.890 | 256,991 |
| DistilBERT | N/A (not run) | N/A | N/A | N/A | N/A | N/A | N/A |

> Note: perfect scores are a strong sign the local `product_dataset.csv` is easy/template-repetitive. On a real/noisy dataset (e.g., Yelp), scores would be much lower and errors more informative.

### Validation highlights (`reports/experiments.csv` / console)
- Best ML config (val): TF-IDF/BoW LogReg baseline achieved val macro-F1 1.0000 on this dataset.
- Best DL config (val): see `reports/experiments.csv` and `reports/dl_history_*.json` (best checkpoint saved to `models/dl_best.pt`).
- Transformer: not run.

## Error analysis

- `reports/error_analysis.csv` was generated. In this run it contains **no misclassified rows** because both evaluated models scored 100% on the test split.
- This means there are no real failure cases to inspect for this dataset; that itself is a limitation (dataset too easy/repetitive).
- For a real dataset, inspect the exported misclassified rows and fill `why_confused` (negation, sarcasm, mixed sentiment, ambiguity).

## Robustness checks (`reports/robustness_results.csv`)

| Model | Misspell F1 | Noisy F1 | Short F1 | Long F1 | Negation flip rate | Mixed->Neutral acc |
|---|---:|---:|---:|---:|---:|---:|
| ML (TF-IDF/LogReg) | 0.9948 | 0.9897 | 1.0000 | 1.0000 | 0.60 | 1.00 |
| BiLSTM | 0.9951 | 0.9231 | 1.0000 | 1.0000 | 0.40 | 1.00 |

Notes:
- “Negation flip rate” measures whether prediction changes on handcrafted negation pairs (small test, indicative only).
- “Mixed->Neutral acc” uses a simple policy (mixed sentiment treated as neutral) for a tiny handcrafted set.

## Computational cost (this run)

- Preprocessing: quick (<1 min) on local CSV.
- Traditional ML: ~seconds (per experiment) on 2,099 train rows.
- BiLSTM: a few minutes on CPU (6 experiments, early stopping).
- Transformer: not run (would be slower on CPU).
- Evaluation: <1 min.
- Hardware: local CPU run (venv Python). Exact machine specs not recorded.

## Limitations

- `product_dataset.csv` is template-like/repetitive; perfect scores likely do not generalize.
- Yelp stars are noisy sentiment labels; 3-star is not truly neutral (fallback only).
- Transformer was not executed in this run (script/notebook provided).
- Robustness tests are small/handwritten and only indicative.
- A sklearn pickle version warning may appear when loading the ML model across sklearn versions; run inside the project venv.

## AI assistance disclosure

AI assistance was used to help write code and structure the project. I reviewed the generated code, ran the pipeline on the local dataset, and results reported here come from generated report files (`reports/final_comparison.csv`, `reports/robustness_results.csv`, `reports/experiments.csv`). I can explain the preprocessing, models, validation strategy, and limitations.
