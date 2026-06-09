"""
Model evaluation for fraud detection.

Evaluates both baseline (Logistic Regression) and primary (XGBoost) models
on the test set using fraud-relevant metrics.

Usage:
    python -m training.evaluate
"""

import json
from pathlib import Path

import joblib
import numpy as np
from loguru import logger
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from training.features import (
    ALL_FEATURES,
    TARGET,
    get_feature_names,
    load_dataset,
    preprocess,
    split_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_model_artifacts() -> tuple:
    """Load saved model, baseline, and configs."""
    xgb_model = joblib.load(MODELS_DIR / "model.pkl")
    baseline_model = joblib.load(MODELS_DIR / "baseline_model.pkl")

    with open(MODELS_DIR / "threshold_config.json") as f:
        threshold_config = json.load(f)

    with open(MODELS_DIR / "preprocessing_config.json") as f:
        preprocess_config = json.load(f)

    return xgb_model, baseline_model, threshold_config, preprocess_config


def evaluate_model(
    model,
    X: np.ndarray,
    y_true: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "Model",
) -> dict:
    """
    Compute comprehensive fraud detection metrics.

    Returns dict with all metrics for reporting.
    """
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    roc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    # Precision at top-K (most suspicious transactions)
    top_k_values = [100, 500, 1000]
    precision_at_k = {}
    sorted_indices = np.argsort(-y_prob)
    for k in top_k_values:
        if k <= len(y_true):
            top_k_labels = y_true[sorted_indices[:k]]
            p_at_k = top_k_labels.sum() / k
            precision_at_k[f"precision@{k}"] = round(float(p_at_k), 4)

    metrics = {
        "model_name": model_name,
        "threshold": threshold,
        "roc_auc": round(float(roc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        **precision_at_k,
    }

    # Pretty print
    logger.info(f"\n{'='*50}")
    logger.info(f"  {model_name} — Test Set Evaluation")
    logger.info(f"{'='*50}")
    logger.info(f"  Threshold:  {threshold:.4f}")
    logger.info(f"  ROC-AUC:    {roc:.4f}")
    logger.info(f"  PR-AUC:     {pr_auc:.4f}")
    logger.info(f"  Precision:  {prec:.4f}")
    logger.info(f"  Recall:     {rec:.4f}")
    logger.info(f"  F1:         {f1:.4f}")
    logger.info(f"  Confusion Matrix:")
    logger.info(f"    TN={cm[0][0]:>6}  FP={cm[0][1]:>4}")
    logger.info(f"    FN={cm[1][0]:>6}  TP={cm[1][1]:>4}")
    for k_label, k_val in precision_at_k.items():
        logger.info(f"  {k_label}: {k_val:.4f}")

    return metrics


def main():
    """Run full evaluation on test set."""
    logger.info("=" * 60)
    logger.info("FRAUD DETECTION MODEL EVALUATION")
    logger.info("=" * 60)

    # Load data and preprocess using saved scaler
    df = load_dataset()

    # Rebuild scaler from saved config
    from sklearn.preprocessing import StandardScaler

    with open(MODELS_DIR / "preprocessing_config.json") as f:
        config = json.load(f)

    scaler = StandardScaler()
    scaler.mean_ = np.array(config["scaler_mean"])
    scaler.scale_ = np.array(config["scaler_scale"])
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(config["scaler_mean"])

    df_processed, _ = preprocess(df, fit_scaler=False, scaler=scaler)
    _, _, test_df = split_data(df_processed)

    feature_names = get_feature_names()
    X_test = test_df[feature_names].values
    y_test = test_df[TARGET].values

    # Load models
    xgb_model, baseline_model, threshold_config, _ = load_model_artifacts()
    optimal_threshold = threshold_config["optimal_threshold"]

    # Evaluate baseline
    baseline_metrics = evaluate_model(
        baseline_model, X_test, y_test,
        threshold=0.5, model_name="Logistic Regression (Baseline)"
    )

    # Evaluate XGBoost with optimal threshold
    xgb_metrics = evaluate_model(
        xgb_model, X_test, y_test,
        threshold=optimal_threshold, model_name="XGBoost (Primary)"
    )

    # Also evaluate XGBoost at 0.5 for comparison
    xgb_metrics_05 = evaluate_model(
        xgb_model, X_test, y_test,
        threshold=0.5, model_name="XGBoost (threshold=0.5)"
    )

    # Save report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "baseline": baseline_metrics,
        "xgboost_optimal": xgb_metrics,
        "xgboost_default": xgb_metrics_05,
    }
    report_path = REPORTS_DIR / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"\nFull report saved to {report_path}")

    # Feature importances
    importances = dict(
        zip(feature_names, xgb_model.feature_importances_.tolist())
    )
    sorted_imp = dict(
        sorted(importances.items(), key=lambda x: x[1], reverse=True)
    )
    with open(REPORTS_DIR / "feature_importances.json", "w") as f:
        json.dump(sorted_imp, f, indent=2)
    logger.info("Feature importances saved to reports/feature_importances.json")

    # Print top 10 features
    logger.info("\nTop 10 Features by Importance:")
    for i, (feat, imp) in enumerate(list(sorted_imp.items())[:10], 1):
        logger.info(f"  {i:>2}. {feat:<10} {imp:.4f}")

    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
