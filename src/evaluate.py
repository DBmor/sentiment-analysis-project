"""
Final evaluation on the TEST set (run ONCE).

Loads the 3 saved models (ML, DL, Transformer if available), evaluates on data/test.csv,
writes confusion matrices and reports to reports/, exports misclassified examples,
and runs simple robustness checks.
"""

import os
import random
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.preprocessing import clean_text, fix_text
from src.utils import LABELS, SEED, compute_metrics, set_seed


def load_test():
    test = pd.read_csv("data/test.csv")
    test["text"] = test["text"].fillna("").astype(str)
    test["clean"] = test["clean"].fillna("").astype(str)
    return test


def save_confusion_matrix(y_true, y_pred, name):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    path = f"reports/confusion_matrix_{name}.png"
    plt.savefig(path)
    plt.close()
    # also save text report
    report = classification_report(y_true, y_pred, target_names=LABELS, digits=4, zero_division=0)
    with open(f"reports/classification_report_{name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved {path} and reports/classification_report_{name}.txt")
    return cm


def count_params_torch(model):
    return sum(p.numel() for p in model.parameters())


# ---------- model loaders / predictors ----------

def predict_ml(test_df):
    pipe = joblib.load("models/ml_best.joblib")
    start = time.time()
    preds = pipe.predict(test_df["clean"]).tolist()
    seconds = time.time() - start
    # parameter count is not straightforward for sklearn pipelines; use feature count as proxy
    n_params = None
    try:
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "coef_"):
            n_params = int(clf.coef_.size + clf.intercept_.size)
    except Exception:
        pass
    return preds, seconds, n_params


def predict_dl_model(test_df):
    # import here so evaluate works even if torch model missing
    from src.train_dl import predict_dl, BiLSTMClassifier, PAD_IDX

    ckpt = torch.load("models/dl_best.pt", map_location="cpu")
    start = time.time()
    preds = predict_dl(test_df["clean"].tolist(), checkpoint_path="models/dl_best.pt", device=torch.device("cpu"))
    seconds = time.time() - start

    # rebuild to count params
    config = ckpt["config"]
    model = BiLSTMClassifier(
        vocab_size=len(ckpt["vocab"]),
        emb_dim=config["emb_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        num_classes=3,
        pad_idx=PAD_IDX,
    )
    model.load_state_dict(ckpt["model_state"])
    n_params = count_params_torch(model)
    return preds, seconds, n_params


def predict_transformer(test_df):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = "models/transformer"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    n_params = count_params_torch(model)

    texts = test_df["text"].apply(fix_text).tolist()
    preds = []
    batch_size = 16
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=256)
            logits = model(**inputs).logits
            preds.extend(torch.argmax(logits, dim=1).numpy().tolist())
    seconds = time.time() - start
    return preds, seconds, n_params


# ---------- robustness helpers ----------

def add_typos(text, p=0.15):
    """Simple typo noise: swap two chars in some words."""
    words = text.split()
    out = []
    for w in words:
        if len(w) > 3 and random.random() < p:
            i = random.randint(1, len(w) - 2)
            w = w[:i] + w[i+1] + w[i] + w[i+2:]
        out.append(w)
    return " ".join(out)


def append_irrelevant(text):
    noise = " please note this is just a random comment about weather and nothing else"
    return text + noise


def run_robustness(models, test_df):
    """Run simple robustness checks. Uses the same (small) test subset for all models."""
    print("\n=== Robustness checks (same test subset for all models) ===")
    subset = test_df.sample(n=min(200, len(test_df)), random_state=SEED).copy()
    y_true = subset["label"].tolist()

    # (a) misspellings
    miss = subset.copy()
    miss["clean"] = miss["clean"].apply(lambda t: clean_text(add_typos(t, p=0.15)))
    miss["text"] = miss["text"].apply(lambda t: add_typos(t, p=0.15))

    # (b) appended irrelevant words
    noise = subset.copy()
    noise["clean"] = noise["clean"].apply(lambda t: clean_text(append_irrelevant(t)))
    noise["text"] = noise["text"].apply(lambda t: append_irrelevant(t))

    # (c) short vs long
    lengths = subset["clean"].str.split().apply(len)
    short = subset[lengths <= lengths.median()].copy()
    long = subset[lengths > lengths.median()].copy()

    # (d) negation pairs (handwritten). We don't have gold labels beyond the pair intent;
    # we check whether the model flips prediction.
    neg_pairs = [
        ("good", "not good"),
        ("I like this product", "I do not like this product"),
        ("the service was great", "the service was not great"),
        ("happy with the quality", "not happy with the quality"),
        ("this is bad", "this is not bad"),
    ]

    # (e) mixed sentiment (handwritten). Policy: treat as neutral (1) for this check.
    # This is a simplifying assumption; mixed reviews can be subjective.
    mixed = [
        "great quality but terrible delivery",
        "I love the product but the price is too high",
        "good food but awful service",
        "the phone is fast but the battery is horrible",
        "nice design but it broke after a week",
    ]
    mixed_labels = [1] * len(mixed)  # expected = neutral by our simple policy

    rows = []
    for model_name, fn in models.items():
        # (a)
        preds_miss, _, _ = fn(miss)
        # (b)
        preds_noise, _, _ = fn(noise)
        # (c)
        preds_short, _, _ = fn(short)
        preds_long, _, _ = fn(long)
        # (d) negation flip rate
        flip_count = 0
        for a, b in neg_pairs:
            pa = fn(pd.DataFrame({"text":[a], "clean":[clean_text(a)], "label":[0]}))[0][0]
            pb = fn(pd.DataFrame({"text":[b], "clean":[clean_text(b)], "label":[0]}))[0][0]
            if pa != pb:
                flip_count += 1
        # (e) mixed
        mixed_df = pd.DataFrame({"text": mixed, "clean": [clean_text(t) for t in mixed], "label": mixed_labels})
        preds_mixed, _, _ = fn(mixed_df)

        row = {
            "model": model_name,
            "misspell_f1_macro": compute_metrics(y_true, preds_miss)["f1_macro"],
            "noisy_f1_macro": compute_metrics(y_true, preds_noise)["f1_macro"],
            "short_f1_macro": compute_metrics(short["label"].tolist(), preds_short)["f1_macro"] if len(short) else None,
            "long_f1_macro": compute_metrics(long["label"].tolist(), preds_long)["f1_macro"] if len(long) else None,
            "negation_flip_rate": flip_count / len(neg_pairs),
            "mixed_expected_neutral_acc": sum(int(p == 1) for p in preds_mixed) / len(mixed_labels),
        }
        rows.append(row)

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv("reports/robustness_results.csv", index=False)
    print("Saved reports/robustness_results.csv")
    return out


def main():
    set_seed(SEED)
    os.makedirs("reports", exist_ok=True)
    random.seed(SEED)

    test_df = load_test()
    print("Test size:", len(test_df))
    print(test_df["label"].value_counts().sort_index().to_string())

    # Models to evaluate (skip transformer if not present)
    model_fns = {
        "ml_tfidf_logreg": predict_ml,
        "dl_bilstm": predict_dl_model,
    }
    if os.path.exists("models/transformer"):
        model_fns["transformer_distilbert"] = predict_transformer
    else:
        print("NOTE: models/transformer not found, skipping transformer evaluation.")

    summary_rows = []
    best_name = None
    best_f1 = -1
    best_preds = None

    for name, fn in model_fns.items():
        print(f"\n=== Evaluating {name} ===")
        preds, seconds, n_params = fn(test_df)
        y_true = test_df["label"].tolist()
        metrics = compute_metrics(y_true, preds)
        cm = save_confusion_matrix(y_true, preds, name)

        row = {"model": name, **metrics, "inference_seconds": round(seconds, 3), "n_params": n_params}
        summary_rows.append(row)
        print("Metrics:", row)
        print("Confusion matrix:\n", cm)

        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_name = name
            best_preds = preds

    summary = pd.DataFrame(summary_rows)
    summary.to_csv("reports/final_comparison.csv", index=False)
    print("\n=== Final comparison (saved to reports/final_comparison.csv) ===")
    print(summary.to_string(index=False))

    # Error analysis for the best model
    print(f"\n=== Error analysis for best model: {best_name} ===")
    test_df = test_df.copy()
    test_df["pred"] = best_preds
    test_df["correct"] = test_df["pred"] == test_df["label"]

    # Error rate per true class
    for label_id, label_name in enumerate(LABELS):
        subset = test_df[test_df["label"] == label_id]
        err_rate = 1 - subset["correct"].mean() if len(subset) else 0.0
        print(f"{label_name}: n={len(subset)} error_rate={err_rate:.4f}")

    # Export 15 random misclassified reviews
    errors = test_df[~test_df["correct"]].copy()
    sample_n = min(15, len(errors))
    sample = errors.sample(n=sample_n, random_state=SEED)[["text", "clean", "label", "pred"]].copy()
    sample["true_label_name"] = sample["label"].map({i: n for i, n in enumerate(LABELS)})
    sample["pred_label_name"] = sample["pred"].map({i: n for i, n in enumerate(LABELS)})
    sample["why_confused"] = ""  # to be filled manually
    sample.to_csv("reports/error_analysis.csv", index=False)
    print(f"Saved {len(sample)} misclassified examples to reports/error_analysis.csv")

    # Robustness checks (same subset for all models)
    run_robustness(model_fns, test_df)

    print("\nDone. (Test set was used ONCE in this script.)")


if __name__ == "__main__":
    main()
