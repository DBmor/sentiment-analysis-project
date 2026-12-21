"""
Train and compare traditional ML baselines for 3-class sentiment.

- Uses only train/val splits (test is reserved for final evaluation).
- Compares BoW vs TF-IDF, unigrams vs unigrams+bigrams, vocab sizes, and models.
- Logs every run to reports/experiments.csv and saves the best pipeline.

Why do tree-based models behave differently from linear models on sparse TF-IDF?
- TF-IDF text features are very high-dimensional and sparse (most values are 0).
- Linear models (Logistic Regression, Linear SVM) work well here because they learn
  a weight per feature and can draw a good linear decision boundary in this large
  sparse space. They are fast and generalize well.
- Tree/forest models split on one feature at a time. With tens of thousands of
  sparse features, useful splits are rare and trees become big/slow and can overfit.
  They usually perform worse than linear models on bag-of-words/TF-IDF text unless
  features are reduced a lot.
"""

import os
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.utils import SEED, compute_metrics, log_experiment, set_seed


def load_splits():
    """Load train/val CSVs created by src.preprocessing."""
    train = pd.read_csv("data/train.csv")
    val = pd.read_csv("data/val.csv")
    # Make sure text is string (no NaN)
    train["clean"] = train["clean"].fillna("").astype(str)
    val["clean"] = val["clean"].fillna("").astype(str)
    return train, val


def make_vectorizer(kind, ngram_range, max_features):
    """Create a BoW or TF-IDF vectorizer with the given settings."""
    if kind == "bow":
        return CountVectorizer(ngram_range=ngram_range, max_features=max_features)
    if kind == "tfidf":
        return TfidfVectorizer(ngram_range=ngram_range, max_features=max_features)
    raise ValueError(f"Unknown vectorizer kind: {kind}")


def make_model(name, C=1.0):
    """Create a classifier. class_weight='balanced' where supported."""
    if name == "logreg":
        # balanced helps because the neutral class is smaller
        return LogisticRegression(
            C=C, max_iter=1000, class_weight="balanced", random_state=SEED
        )
    if name == "linear_svc":
        return LinearSVC(C=C, class_weight="balanced", random_state=SEED)
    if name == "multinomial_nb":
        # MultinomialNB does not support class_weight
        return MultinomialNB()
    if name == "random_forest":
        # Small/limited forest so it runs faster on sparse text
        return RandomForestClassifier(
            n_estimators=100, max_depth=30, class_weight="balanced",
            random_state=SEED, n_jobs=-1
        )
    raise ValueError(f"Unknown model: {name}")


def run_experiment(name, vec_kind, ngram_range, max_features, model_name, C=1.0,
                   use_chi2=False, chi2_k=5000, train_df=None, val_df=None):
    """Build a pipeline, train on train, score on val, log the result."""
    vectorizer = make_vectorizer(vec_kind, ngram_range, max_features)
    model = make_model(model_name, C=C)

    steps = [("vectorizer", vectorizer)]
    if use_chi2:
        # Feature selection (chi2 works with non-negative BoW/TF-IDF features)
        steps.append(("select", SelectKBest(chi2, k=min(chi2_k, max_features))))
    steps.append(("clf", model))
    pipe = Pipeline(steps)

    start = time.time()
    pipe.fit(train_df["clean"], train_df["label"])
    preds = pipe.predict(val_df["clean"])
    seconds = time.time() - start

    metrics = compute_metrics(val_df["label"], preds)
    config = {
        "vectorizer": vec_kind,
        "ngram_range": str(ngram_range),
        "max_features": max_features,
        "model": model_name,
        "C": C,
        "chi2": use_chi2,
        "chi2_k": chi2_k if use_chi2 else None,
        "class_weight": "balanced" if model_name != "multinomial_nb" else None,
    }
    log_experiment(name, config, split="val", metrics=metrics, seconds=seconds)

    print(f"{name} | f1_macro={metrics['f1_macro']:.4f} acc={metrics['accuracy']:.4f} "
          f"| {seconds:.1f}s | {config}")
    return pipe, metrics, config


def main():
    set_seed(SEED)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df, val_df = load_splits()
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

    results = []  # (name, f1_macro, pipe, config, metrics)

    # 1) Compare BoW vs TF-IDF, (1,1) vs (1,2), max_features [5000, 20000]
    #    with LogisticRegression (a strong linear baseline)
    print("\n=== BoW/TF-IDF + ngram + vocab size comparison (LogReg) ===")
    for vec_kind in ["bow", "tfidf"]:
        for ngram in [(1, 1), (1, 2)]:
            for max_feat in [5000, 20000]:
                name = f"{vec_kind}_logreg_ng{ngram[0]}{ngram[1]}_mf{max_feat}"
                pipe, metrics, config = run_experiment(
                    name, vec_kind, ngram, max_feat, "logreg", C=1.0,
                    train_df=train_df, val_df=val_df,
                )
                results.append((name, metrics["f1_macro"], pipe, config, metrics))

    # 2) Compare models on a solid TF-IDF config
    print("\n=== Model comparison on TF-IDF (1,2), max_features=20000 ===")
    base_vec = "tfidf"
    base_ngram = (1, 2)
    base_mf = 20000
    for model_name in ["logreg", "linear_svc", "multinomial_nb"]:
        name = f"{base_vec}_{model_name}_ng12_mf{base_mf}"
        pipe, metrics, config = run_experiment(
            name, base_vec, base_ngram, base_mf, model_name, C=1.0,
            train_df=train_df, val_df=val_df,
        )
        results.append((name, metrics["f1_macro"], pipe, config, metrics))

    # 3) ONE RandomForest run for comparison (trees on sparse TF-IDF are usually weaker/slower)
    print("\n=== One RandomForest run (comparison) ===")
    name = "tfidf_random_forest_ng12_mf5000"
    pipe, metrics, config = run_experiment(
        name, "tfidf", (1, 2), 5000, "random_forest", C=1.0,
        train_df=train_df, val_df=val_df,
    )
    results.append((name, metrics["f1_macro"], pipe, config, metrics))

    # 4) ONE chi2 feature-selection run
    print("\n=== One chi2 feature-selection run ===")
    name = "tfidf_logreg_ng12_mf20000_chi2k5000"
    pipe, metrics, config = run_experiment(
        name, "tfidf", (1, 2), 20000, "logreg", C=1.0,
        use_chi2=True, chi2_k=5000,
        train_df=train_df, val_df=val_df,
    )
    results.append((name, metrics["f1_macro"], pipe, config, metrics))

    # 5) Tune C in [0.1, 1, 10] for the best config so far
    print("\n=== Tune C for the best config so far ===")
    # Pick best by validation macro F1
    best_name, best_f1, best_pipe, best_config, best_metrics = max(results, key=lambda x: x[1])
    print(f"Best so far: {best_name} (val f1_macro={best_f1:.4f})")

    # Only tune C for models that use C
    if best_config["model"] in ["logreg", "linear_svc"]:
        for C in [0.1, 1.0, 10.0]:
            name = f"tuned_{best_config['model']}_{best_config['vectorizer']}_ng{best_config['ngram_range'].strip('()').replace(', ','')}_mf{best_config['max_features']}_C{C}"
            pipe, metrics, config = run_experiment(
                name,
                best_config["vectorizer"],
                eval(best_config["ngram_range"]),  # stored as string like "(1, 2)"
                best_config["max_features"],
                best_config["model"],
                C=C,
                use_chi2=best_config.get("chi2", False),
                chi2_k=best_config.get("chi2_k") or 5000,
                train_df=train_df,
                val_df=val_df,
            )
            results.append((name, metrics["f1_macro"], pipe, config, metrics))
    else:
        print("Best model has no C parameter to tune; skipping C tuning.")

    # Select final best by validation macro F1 (VALIDATION ONLY - never test)
    best_name, best_f1, best_pipe, best_config, best_metrics = max(results, key=lambda x: x[1])
    print("\n=== BEST MODEL (by validation macro F1) ===")
    print("Name:", best_name)
    print("Val macro F1:", round(best_f1, 4))
    print("Config:", best_config)
    print("Metrics:", best_metrics)

    # Save the best pipeline (vectorizer + model) for later evaluation
    joblib.dump(best_pipe, "models/ml_best.joblib")
    print("Saved best pipeline to models/ml_best.joblib")
    print("All experiment rows logged to reports/experiments.csv")


if __name__ == "__main__":
    main()
