"""
Fine-tune DistilBERT for 3-class sentiment.

- Uses train/val splits only (test is reserved for final evaluation).
- Trains on a documented random subset (up to 5000 rows) for speed.
- Saves model + tokenizer to models/transformer.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed as hf_set_seed,
    EarlyStoppingCallback,
)

from src.preprocessing import fix_text
from src.utils import SEED, compute_metrics, log_experiment, set_seed

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
SUBSET_SIZE = 5000  # documented subset for speed


def load_splits():
    train = pd.read_csv("data/train.csv")
    val = pd.read_csv("data/val.csv")
    # Transformer uses lightly cleaned original text
    train["text"] = train["text"].fillna("").astype(str).apply(fix_text)
    val["text"] = val["text"].fillna("").astype(str).apply(fix_text)
    return train, val


def make_hf_dataset(df):
    # Hugging Face Dataset expects columns: text, label
    return Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True))


def tokenize_fn(batch, tokenizer):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)


def compute_metrics_hf(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    metrics = compute_metrics(labels, preds)
    # Trainer expects float values
    return {k: float(v) for k, v in metrics.items()}


def main():
    set_seed(SEED)
    hf_set_seed(SEED)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df, val_df = load_splits()
    print(f"Full train size: {len(train_df)}, Val size: {len(val_df)}")

    # Use a documented random subset of training data (or all if smaller)
    n = min(SUBSET_SIZE, len(train_df))
    train_small = train_df.sample(n=n, random_state=SEED).reset_index(drop=True)
    print(f"Training on subset: {len(train_small)} rows (random, seed={SEED})")
    print("NOTE: Trained on a subset for speed. Mention this in the README.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = make_hf_dataset(train_small)
    val_ds = make_hf_dataset(val_df)
    train_ds = train_ds.map(lambda b: tokenize_fn(b, tokenizer), batched=True)
    val_ds = val_ds.map(lambda b: tokenize_fn(b, tokenizer), batched=True)

    # Keep only needed columns
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in ["input_ids", "attention_mask", "label"]])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in ["input_ids", "attention_mask", "label"]])

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    use_fp16 = torch.cuda.is_available()  # only on GPU

    args = TrainingArguments(
        output_dir="reports/transformer_checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=2,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=20,
        report_to="none",
        fp16=use_fp16,
        seed=SEED,
        data_seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics_hf,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )

    start = time.time()
    trainer.train()
    seconds = time.time() - start
    print(f"Training time (seconds): {round(seconds, 2)}")

    # Evaluate on validation (selection/tuning context) and log
    eval_metrics = trainer.evaluate()
    # Keep only our metric keys
    metrics = {
        "accuracy": float(eval_metrics.get("eval_accuracy", 0.0)),
        "precision_macro": float(eval_metrics.get("eval_precision_macro", 0.0)),
        "recall_macro": float(eval_metrics.get("eval_recall_macro", 0.0)),
        "f1_macro": float(eval_metrics.get("eval_f1_macro", 0.0)),
        "f1_negative": float(eval_metrics.get("eval_f1_negative", 0.0)),
        "f1_neutral": float(eval_metrics.get("eval_f1_neutral", 0.0)),
        "f1_positive": float(eval_metrics.get("eval_f1_positive", 0.0)),
    }

    config = {
        "model": MODEL_NAME,
        "max_length": MAX_LEN,
        "subset_size": n,
        "epochs": 2,
        "lr": 2e-5,
        "batch_size": 16,
        "weight_decay": 0.01,
        "fp16": use_fp16,
    }
    log_experiment("transformer_distilbert", config, split="val", metrics=metrics, seconds=seconds)

    # Save model and tokenizer
    trainer.save_model("models/transformer")
    tokenizer.save_pretrained("models/transformer")
    print("Saved transformer model/tokenizer to models/transformer")
    print("Val metrics:", metrics)
    print("Trained on a subset of", n, "reviews. Copy this note to README.")


if __name__ == "__main__":
    main()
