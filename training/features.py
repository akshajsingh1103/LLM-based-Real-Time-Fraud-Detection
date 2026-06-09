"""
Feature engineering and data loading for fraud detection.

Handles:
- Loading the raw credit card fraud dataset
- Inspecting class imbalance
- Preprocessing (scaling Amount and Time)
- Stratified train/validation/test splitting
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Features that need scaling (V1-V28 are already PCA-transformed)
SCALE_FEATURES = ["Time", "Amount"]
V_FEATURES = [f"V{i}" for i in range(1, 29)]
ALL_FEATURES = ["Time"] + V_FEATURES + ["Amount"]
TARGET = "Class"


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the credit card fraud dataset from CSV."""
    path = path or RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run: python scripts/download_dataset.py"
        )
    df = pd.read_csv(path)
    logger.info(f"Loaded dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def inspect_imbalance(df: pd.DataFrame) -> dict:
    """Log and return class distribution statistics."""
    counts = df[TARGET].value_counts()
    total = len(df)
    stats = {
        "total_transactions": total,
        "legit_count": int(counts.get(0, 0)),
        "fraud_count": int(counts.get(1, 0)),
        "fraud_rate_pct": round(counts.get(1, 0) / total * 100, 4),
        "imbalance_ratio": round(counts.get(0, 0) / max(counts.get(1, 1), 1), 1),
    }
    logger.info(
        f"Class distribution — "
        f"Legit: {stats['legit_count']:,} | "
        f"Fraud: {stats['fraud_count']:,} | "
        f"Fraud rate: {stats['fraud_rate_pct']}% | "
        f"Imbalance ratio: {stats['imbalance_ratio']}:1"
    )
    return stats


def get_feature_names() -> list[str]:
    """Return ordered list of feature column names."""
    return ALL_FEATURES.copy()


def preprocess(
    df: pd.DataFrame,
    fit_scaler: bool = True,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Preprocess the dataset: scale Time and Amount.

    V1-V28 are already PCA-transformed and don't need additional scaling.

    Args:
        df: Raw dataframe
        fit_scaler: If True, fit a new scaler. If False, use provided scaler.
        scaler: Pre-fitted scaler (required if fit_scaler=False)

    Returns:
        Preprocessed dataframe and the fitted scaler
    """
    df = df.copy()

    if fit_scaler:
        scaler = StandardScaler()
        df[SCALE_FEATURES] = scaler.fit_transform(df[SCALE_FEATURES])
    else:
        if scaler is None:
            raise ValueError("Must provide scaler when fit_scaler=False")
        df[SCALE_FEATURES] = scaler.transform(df[SCALE_FEATURES])

    return df, scaler


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified split into train/validation/test sets (60/20/20 default).

    Returns:
        (train_df, val_df, test_df)
    """
    # First split: separate test set
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[TARGET]
    )
    # Second split: separate validation from training
    val_fraction = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_fraction, random_state=random_state,
        stratify=train_val[TARGET]
    )

    logger.info(
        f"Split sizes — Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}"
    )
    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        fraud_n = split[TARGET].sum()
        logger.info(f"  {name} frauds: {fraud_n} ({fraud_n/len(split)*100:.3f}%)")

    return train, val, test


def save_preprocessing_config(scaler: StandardScaler, output_dir: Path | None = None):
    """Save scaler parameters for reproducible preprocessing."""
    output_dir = output_dir or MODELS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "scale_features": SCALE_FEATURES,
        "all_features": ALL_FEATURES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    config_path = output_dir / "preprocessing_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Saved preprocessing config to {config_path}")
    return config_path
