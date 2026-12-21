"""
Train a simple BiLSTM sentiment classifier (PyTorch).

- Uses train/val splits only (test is reserved for final evaluation).
- Baseline: emb_dim=100, max_len=200, dropout=0.5, lr=1e-3
- Experiments change ONE thing at a time vs baseline.
- Saves per-epoch history JSON to reports/, logs to reports/experiments.csv,
  and saves the best model (+ vocab + config) to models/dl_best.pt.
"""

import json
import os
import random
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.utils import SEED, compute_metrics, log_experiment, set_seed

# Special token ids
PAD_IDX = 0
UNK_IDX = 1


def load_splits():
    """Load train/val CSVs."""
    train = pd.read_csv("data/train.csv")
    val = pd.read_csv("data/val.csv")
    train["clean"] = train["clean"].fillna("").astype(str)
    val["clean"] = val["clean"].fillna("").astype(str)
    return train, val


def build_vocab(texts, max_size=20000, min_freq=2):
    """Build vocabulary from TRAIN texts only.

    Returns word2idx dict. PAD=0, UNK=1 are reserved.
    """
    counter = Counter()
    for t in texts:
        counter.update(t.split())

    # Keep most common words that meet min_freq, up to max_size (including specials)
    vocab_words = [w for w, c in counter.most_common() if c >= min_freq]
    vocab_words = vocab_words[: max_size - 2]  # leave room for PAD, UNK

    word2idx = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
    for i, w in enumerate(vocab_words, start=2):
        word2idx[w] = i
    return word2idx


def encode_text(text, word2idx, max_len):
    """Convert one text to a fixed-length list of token ids (pad/truncate)."""
    tokens = str(text).split()
    ids = [word2idx.get(tok, UNK_IDX) for tok in tokens]
    # Truncate
    ids = ids[:max_len]
    # Pad
    if len(ids) < max_len:
        ids = ids + [PAD_IDX] * (max_len - len(ids))
    return ids


class TextDataset(Dataset):
    """Simple Dataset holding encoded sequences and labels."""

    def __init__(self, texts, labels, word2idx, max_len):
        self.seqs = [encode_text(t, word2idx, max_len) for t in texts]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.tensor(self.seqs[idx], dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


class BiLSTMClassifier(nn.Module):
    """Embedding -> BiLSTM -> max-pool over time -> Dropout -> Linear(3)."""

    def __init__(self, vocab_size, emb_dim, hidden_dim, dropout, num_classes=3, pad_idx=PAD_IDX):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)                 # (batch, seq_len, emb_dim)
        out, _ = self.lstm(emb)                 # (batch, seq_len, hidden*2)

        # Max-pool over time, but ignore padding positions
        mask = (x != self.pad_idx).unsqueeze(-1)  # (batch, seq_len, 1)
        out = out.masked_fill(~mask, -1e9)
        pooled, _ = out.max(dim=1)              # (batch, hidden*2)

        pooled = self.dropout(pooled)
        logits = self.fc(pooled)                # (batch, num_classes)
        return logits


def get_device():
    """Use GPU if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_class_weights(labels, num_classes=3):
    """Compute simple class weights inversely proportional to class frequency."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    # Avoid division by zero
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    total_n = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        # Gradient clipping to keep training stable
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item() * len(y)
        total_n += len(y)

    return total_loss / max(total_n, 1)


def evaluate_model(model, loader, criterion, device):
    """Return average loss and predictions/labels for metric calculation."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * len(y)
            total_n += len(y)

            preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
            all_preds.extend(preds)
            all_labels.extend(y.cpu().numpy().tolist())

    avg_loss = total_loss / max(total_n, 1)
    return avg_loss, all_labels, all_preds


def run_experiment(name, config, train_df, val_df, device):
    """Run one BiLSTM experiment and return best val metrics + history."""
    set_seed(SEED)

    # Build vocab from TRAIN only
    word2idx = build_vocab(train_df["clean"], max_size=20000, min_freq=2)
    vocab_size = len(word2idx)

    # DataLoaders
    train_ds = TextDataset(train_df["clean"], train_df["label"], word2idx, config["max_len"])
    val_ds = TextDataset(val_df["clean"], val_df["label"], word2idx, config["max_len"])
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

    # Model
    model = BiLSTMClassifier(
        vocab_size=vocab_size,
        emb_dim=config["emb_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        num_classes=3,
        pad_idx=PAD_IDX,
    ).to(device)

    # Class weights help with the smaller neutral class
    class_weights = make_class_weights(train_df["label"].values, num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", 0.0)
    )

    history = []
    best_f1 = -1.0
    best_state = None
    best_metrics = None
    no_improve = 0
    start = time.time()

    for epoch in range(1, config["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, y_true, y_pred = evaluate_model(model, val_loader, criterion, device)
        metrics = compute_metrics(y_true, y_pred)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_f1_macro": round(metrics["f1_macro"], 4),
            "val_accuracy": round(metrics["accuracy"], 4),
        }
        history.append(row)
        print(f"  epoch {epoch}: train_loss={row['train_loss']} val_loss={row['val_loss']} "
              f"val_f1={row['val_f1_macro']} val_acc={row['val_accuracy']}")

        # Early stopping on validation macro F1
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_metrics = metrics
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config["patience"]:
                print(f"  Early stopping at epoch {epoch} (no val F1 improvement for {config['patience']} epochs)")
                break

    seconds = time.time() - start

    # Save per-epoch history JSON
    os.makedirs("reports", exist_ok=True)
    history_path = os.path.join("reports", f"dl_history_{name}.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({"name": name, "config": config, "history": history}, f, indent=2)

    # Log experiment (validation metrics only)
    log_experiment(name, config, split="val", metrics=best_metrics, seconds=seconds)
    print(f"  -> best val f1_macro={best_f1:.4f} time={seconds:.1f}s saved {history_path}")

    return {
        "name": name,
        "config": config,
        "best_f1": best_f1,
        "best_metrics": best_metrics,
        "best_state": best_state,
        "vocab": word2idx,
        "seconds": seconds,
    }


def predict_dl(texts, checkpoint_path="models/dl_best.pt", device=None):
    """Load the saved BiLSTM checkpoint and predict labels for a list of texts.

    Rebuilds the vocab and model from the checkpoint (no retraining).
    """
    if device is None:
        device = torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]
    word2idx = ckpt["vocab"]

    model = BiLSTMClassifier(
        vocab_size=len(word2idx),
        emb_dim=config["emb_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        num_classes=3,
        pad_idx=PAD_IDX,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Encode and predict in batches
    seqs = [encode_text(t, word2idx, config["max_len"]) for t in texts]
    preds = []
    batch_size = 64
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = torch.tensor(seqs[i:i + batch_size], dtype=torch.long).to(device)
            logits = model(batch)
            batch_preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
            preds.extend(batch_preds)
    return preds


def main():
    set_seed(SEED)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df, val_df = load_splits()
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")
    print("Class counts (train):")
    print(train_df["label"].value_counts().sort_index().to_string())

    device = get_device()
    print("Device:", device)

    # Baseline config (kept small/fast for CPU)
    baseline = {
        "emb_dim": 100,
        "hidden_dim": 128,
        "max_len": 200,
        "dropout": 0.5,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "batch_size": 64,
        "epochs": 4,      # small for speed; early stopping may stop earlier
        "patience": 2,
    }

    # Experiments: baseline + ONE change at a time
    experiments = [
        ("dl_baseline", baseline.copy()),
        ("dl_emb200", {**baseline, "emb_dim": 200}),
        ("dl_maxlen100", {**baseline, "max_len": 100}),
        ("dl_dropout03", {**baseline, "dropout": 0.3}),
        ("dl_weightdecay", {**baseline, "weight_decay": 1e-5}),
        ("dl_lr3e4", {**baseline, "lr": 3e-4}),
    ]

    results = []
    for name, config in experiments:
        print(f"\n=== Running {name} ===")
        print("Config:", config)
        res = run_experiment(name, config, train_df, val_df, device)
        results.append(res)

    # Pick best by validation macro F1 (VALIDATION ONLY - never test)
    best = max(results, key=lambda r: r["best_f1"])
    print("\n=== BEST DL MODEL (by validation macro F1) ===")
    print("Name:", best["name"])
    print("Val macro F1:", round(best["best_f1"], 4))
    print("Config:", best["config"])
    print("Metrics:", best["best_metrics"])

    # Save best model + vocab + config
    checkpoint = {
        "model_state": best["best_state"],
        "vocab": best["vocab"],
        "config": best["config"],
        "name": best["name"],
        "val_metrics": best["best_metrics"],
    }
    torch.save(checkpoint, "models/dl_best.pt")
    print("Saved best DL model to models/dl_best.pt")


if __name__ == "__main__":
    main()
