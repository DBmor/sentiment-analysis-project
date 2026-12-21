"""
Data loading and preprocessing.

Preferred (fast): local data/product_dataset.csv (columns: Text, Label).
Fallback: Yelp Review Full (Hugging Face parquet).

Label policy:
- Negative -> 0
- Neutral  -> 1
- Positive -> 2

Splits are saved as data/train.csv, data/val.csv, data/test.csv.
"""

import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import SEED, set_seed

# Subset sizes (used only for the Yelp fallback)
TRAIN_POOL_SIZE = 20000
TEST_SIZE = 3000

PRODUCT_CSV = "data/product_dataset.csv"


def fix_text(text):
    """Light cleaning used for the transformer (keeps most punctuation/case)."""
    if text is None:
        return ""
    text = str(text).replace("\\n", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text(text):
    """Stronger cleaning for ML/DL: lowercase, remove URLs/special chars.

    Keeps ! ? and apostrophes. Keeps stop words (so 'not' stays).
    """
    text = fix_text(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s!?']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def map_label(star_label):
    """Map Yelp 0-4 star labels to 3 classes (fallback path)."""
    if star_label in (0, 1):
        return 0
    if star_label == 2:
        return 1
    if star_label in (3, 4):
        return 2
    raise ValueError(f"Unexpected label: {star_label}")


def map_label_name(name):
    """Map string label to id."""
    name = str(name).strip().lower()
    if name == "negative":
        return 0
    if name == "neutral":
        return 1
    if name == "positive":
        return 2
    raise ValueError(f"Unexpected label: {name}")


def make_near_key(cleaned_text, n_chars=80):
    return cleaned_text[:n_chars]


def drop_empty_and_duplicates(df, name="data"):
    """Drop empty and exact/near-duplicate rows (used for Yelp fallback)."""
    before = len(df)
    df = df[df["clean"].str.strip() != ""].copy()
    df = df[df["clean"].str.len() > 2].copy()
    after_empty = len(df)
    df = df.drop_duplicates(subset=["clean"]).copy()
    after_exact = len(df)
    df["near_key"] = df["clean"].apply(make_near_key)
    df = df.drop_duplicates(subset=["near_key"]).copy()
    df = df.drop(columns=["near_key"])
    after_near = len(df)
    print(f"[{name}] removed empty: {before - after_empty}, "
          f"exact dupes: {after_empty - after_exact}, "
          f"near dupes: {after_exact - after_near}, remaining: {after_near}")
    return df


def build_splits(train_pool_size=TRAIN_POOL_SIZE, test_size=TEST_SIZE, seed=SEED):
    """Load dataset, clean, split, and save train/val/test CSVs."""
    set_seed(seed)
    os.makedirs("data", exist_ok=True)

    if os.path.exists(PRODUCT_CSV):
        print(f"Loading local dataset: {PRODUCT_CSV}")
        df = pd.read_csv(PRODUCT_CSV)
        # Support either (Text, Label) or (text, label)
        cols_lower = {c.lower(): c for c in df.columns}
        text_col = cols_lower.get("text", df.columns[0])
        label_col = cols_lower.get("label", df.columns[1])
        df = pd.DataFrame({"text": df[text_col], "label_name": df[label_col]})
        df["label"] = df["label_name"].apply(map_label_name)
        print("Total rows:", len(df))

        # Clean
        df["clean"] = df["text"].apply(clean_text)
        df["text"] = df["text"].apply(fix_text)

        # Drop empty rows only.
        # NOTE: this dataset contains repeated template texts; we keep them so we have
        # enough rows to train quickly. This limitation should be mentioned in README.
        before = len(df)
        df = df[df["clean"].str.strip() != ""].copy()
        df = df[df["clean"].str.len() > 2].copy()
        print(f"[product_dataset] removed empty: {before - len(df)}, remaining: {len(df)}")

        # Stratified split: 70% train, 15% val, 15% test
        train_df, temp_df = train_test_split(
            df, test_size=0.30, random_state=seed, stratify=df["label"]
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=seed, stratify=temp_df["label"]
        )

        cols = ["text", "clean", "label"]
        train_df = train_df[cols].reset_index(drop=True)
        val_df = val_df[cols].reset_index(drop=True)
        test_df = test_df[cols].reset_index(drop=True)

    else:
        # Fallback: Yelp (slower, needs internet)
        print("Loading yelp_review_full from Hugging Face...")
        base = "https://huggingface.co/datasets/Yelp/yelp_review_full/resolve/main"
        train_url = f"{base}/yelp_review_full/train-00000-of-00001.parquet"
        test_url = f"{base}/yelp_review_full/test-00000-of-00001.parquet"
        print("Reading train parquet (this may take a few minutes the first time)...")
        try:
            train_full = pd.read_parquet(train_url)
            print("Reading test parquet...")
            test_full = pd.read_parquet(test_url)
        except ImportError as e:
            raise SystemExit(
                "Missing dependency for reading parquet. Run: pip install pyarrow\n"
                f"Original error: {e}"
            )
        print("Full dataset: train =", len(train_full), ", test =", len(test_full))

        train_raw = train_full.sample(n=train_pool_size, random_state=seed)
        test_raw = test_full.sample(n=test_size, random_state=seed)
        train_df = pd.DataFrame({"text": train_raw["text"].values, "star": train_raw["label"].values})
        test_df = pd.DataFrame({"text": test_raw["text"].values, "star": test_raw["label"].values})
        train_df["label"] = train_df["star"].apply(map_label)
        test_df["label"] = test_df["star"].apply(map_label)
        train_df["clean"] = train_df["text"].apply(clean_text)
        test_df["clean"] = test_df["text"].apply(clean_text)
        train_df["text"] = train_df["text"].apply(fix_text)
        test_df["text"] = test_df["text"].apply(fix_text)
        train_df = drop_empty_and_duplicates(train_df, name="train_pool")
        test_df = drop_empty_and_duplicates(test_df, name="test")
        # leak check
        train_keys = set(train_df["clean"])
        before_leak = len(test_df)
        test_df = test_df[~test_df["clean"].isin(train_keys)].copy()
        print(f"[leak check] removed {before_leak - len(test_df)} test rows also found in train")
        train_df, val_df = train_test_split(
            train_df, test_size=0.15, random_state=seed, stratify=train_df["label"]
        )
        cols = ["text", "clean", "label"]
        train_df = train_df[cols].reset_index(drop=True)
        val_df = val_df[cols].reset_index(drop=True)
        test_df = test_df[cols].reset_index(drop=True)

    # Save
    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    # Print sizes and class proportions
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"\n{name}: {len(d)} rows")
        if len(d) == 0:
            continue
        counts = d["label"].value_counts().sort_index()
        props = (counts / len(d) * 100).round(2)
        for label_id, label_name in enumerate(["negative", "neutral", "positive"]):
            c = int(counts.get(label_id, 0))
            p = float(props.get(label_id, 0.0))
            print(f"  {label_id} {label_name}: {c} ({p}%)")

    print("\nSaved: data/train.csv, data/val.csv, data/test.csv")
    return train_df, val_df, test_df


if __name__ == "__main__":
    build_splits()
