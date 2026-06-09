"""
Model training for fraud detection.

Trains two models:
1. Logistic Regression (baseline)
2. XGBoost (primary model with scale_pos_weight for imbalance)

Includes threshold tuning on validation set to maximize F1.

Usage:
    python -m training.train
"""

import json
from pathlib import Path

import joblib
import numpy as np
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from xgboost import XGBClassifier

from training.features import (
    ALL_FEATURES,
    TARGET,
    get_feature_names,
    inspect_imbalance,
    load_dataset,
    preprocess,
    save_preprocessing_config,
    split_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def compute_scale_pos_weight(y: np.ndarray) -> float:
    """Compute scale_pos_weight for XGBoost from class distribution."""
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    weight = n_neg / max(n_pos, 1)
    logger.info(f"Computed scale_pos_weight: {weight:.1f}")
    return weight


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold that maximizes F1 score on validation set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    # Compute F1 for each threshold
    f1_scores = []
    for p, r in zip(precisions[:-1], recalls[:-1]):
        if p + r == 0:
            f1_scores.append(0)
        else:
            f1_scores.append(2 * p * r / (p + r))

    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1 = f1_scores[best_idx]

    logger.info(f"Optimal threshold: {best_threshold:.4f} (F1={best_f1:.4f})")
    return best_threshold


def train_baseline(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train logistic regression baseline with class weight balancing."""
    logger.info("Training baseline model (Logistic Regression)...")
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
    )
    model.fit(X_train, y_train)
    logger.info("Baseline model trained.")
    return model


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    scale_pos_weight: float,
) -> XGBClassifier:
    """Train XGBoost model with imbalance-aware weighting."""
    logger.info("Training XGBoost model...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)
    logger.info("XGBoost model trained.")
    return model


def save_artifacts(
    xgb_model: XGBClassifier,
    baseline_model: LogisticRegression,
    threshold: float,
    feature_names: list[str],
):
    """Save all model artifacts to disk."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save models
    joblib.dump(xgb_model, MODELS_DIR / "model.pkl")
    joblib.dump(baseline_model, MODELS_DIR / "baseline_model.pkl")
    logger.info(f"Models saved to {MODELS_DIR}")

    # Save feature list
    with open(MODELS_DIR / "feature_list.json", "w") as f:
        json.dump(feature_names, f, indent=2)

    # Save threshold config
    threshold_config = {
        "optimal_threshold": threshold,
        "fraud_threshold": 0.5,
        "review_threshold": 0.3,
    }
    with open(MODELS_DIR / "threshold_config.json", "w") as f:
        json.dump(threshold_config, f, indent=2)

    logger.info("All artifacts saved.")


def main():
    """Full training pipeline."""
    logger.info("=" * 60)
    logger.info("FRAUD DETECTION MODEL TRAINING")
    logger.info("=" * 60)

    # Load and inspect data
    df = load_dataset()
    stats = inspect_imbalance(df)

    # Save imbalance stats
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "data_summary.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Preprocess
    df_processed, scaler = preprocess(df, fit_scaler=True)
    save_preprocessing_config(scaler)

    # Split
    train_df, val_df, test_df = split_data(df_processed)

    feature_names = get_feature_names()
    X_train = train_df[feature_names].values
    y_train = train_df[TARGET].values
    X_val = val_df[feature_names].values
    y_val = val_df[TARGET].values

    # Train baseline
    baseline = train_baseline(X_train, y_train)
    baseline_val_proba = baseline.predict_proba(X_val)[:, 1]
    baseline_f1 = f1_score(y_val, (baseline_val_proba >= 0.5).astype(int))
    logger.info(f"Baseline F1 (val, threshold=0.5): {baseline_f1:.4f}")

    # Train XGBoost
    spw = compute_scale_pos_weight(y_train)
    xgb = train_xgboost(X_train, y_train, scale_pos_weight=spw)

    # Threshold tuning on validation set
    xgb_val_proba = xgb.predict_proba(X_val)[:, 1]
    optimal_threshold = find_optimal_threshold(y_val, xgb_val_proba)

    # Save everything
    save_artifacts(xgb, baseline, optimal_threshold, feature_names)

    # Quick validation summary
    xgb_preds = (xgb_val_proba >= optimal_threshold).astype(int)
    xgb_f1 = f1_score(y_val, xgb_preds)
    logger.info(f"XGBoost F1 (val, threshold={optimal_threshold:.4f}): {xgb_f1:.4f}")

    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE — Run evaluate.py for full metrics")
    logger.info("=" * 60)

    return xgb, baseline, optimal_threshold


if __name__ == "__main__":
    main()
