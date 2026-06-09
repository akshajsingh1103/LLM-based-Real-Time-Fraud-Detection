"""
Model predictor for the scoring service.

Loads model artifacts and provides low-latency prediction with
optional SHAP-based per-instance feature explanations.
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
from loguru import logger
from sklearn.preprocessing import StandardScaler

from scoring_service.schemas import Decision, FeatureContribution

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


class FraudPredictor:
    """Encapsulates model loading and prediction logic."""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names: list[str] = []
        self.threshold_block: float = 0.5
        self.threshold_review: float = 0.3
        self.use_shap: bool = False
        self.shap_explainer = None
        self._loaded = False

    def load(self, models_dir: Path | None = None):
        """Load all model artifacts from disk."""
        models_dir = models_dir or MODELS_DIR

        # Load model
        model_path = models_dir / "model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: python -m training.train"
            )
        self.model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")

        # Load feature list
        with open(models_dir / "feature_list.json") as f:
            self.feature_names = json.load(f)

        # Load preprocessing config and rebuild scaler
        with open(models_dir / "preprocessing_config.json") as f:
            config = json.load(f)
        self.scaler = StandardScaler()
        self.scaler.mean_ = np.array(config["scaler_mean"])
        self.scaler.scale_ = np.array(config["scaler_scale"])
        self.scaler.var_ = self.scaler.scale_ ** 2
        self.scaler.n_features_in_ = len(config["scaler_mean"])
        self._scale_features = config["scale_features"]
        self._scale_indices = [
            self.feature_names.index(f) for f in self._scale_features
        ]

        # Load thresholds
        with open(models_dir / "threshold_config.json") as f:
            thresholds = json.load(f)
        self.threshold_block = float(
            os.getenv("FRAUD_THRESHOLD", thresholds.get("fraud_threshold", 0.5))
        )
        self.threshold_review = float(
            os.getenv("REVIEW_THRESHOLD", thresholds.get("review_threshold", 0.3))
        )

        # Optional SHAP
        self.use_shap = os.getenv("USE_SHAP", "false").lower() == "true"
        if self.use_shap:
            try:
                import shap
                self.shap_explainer = shap.TreeExplainer(self.model)
                logger.info("SHAP explainer initialized")
            except ImportError:
                logger.warning("SHAP not installed, falling back to native importances")
                self.use_shap = False

        self._loaded = True
        logger.info(
            f"Predictor ready — block>={self.threshold_block}, "
            f"review>={self.threshold_review}, shap={self.use_shap}"
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _preprocess(self, features: np.ndarray) -> np.ndarray:
        """Apply scaling to Time and Amount features."""
        features = features.copy()
        scale_values = features[self._scale_indices].reshape(1, -1)
        scaled = self.scaler.transform(scale_values)
        features[self._scale_indices] = scaled.flatten()
        return features

    def predict(
        self, feature_values: list[float]
    ) -> tuple[float, Decision, list[FeatureContribution]]:
        """
        Score a single transaction.

        Args:
            feature_values: Ordered feature array [Time, V1..V28, Amount]

        Returns:
            (fraud_score, decision, top_features)
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        raw = np.array(feature_values, dtype=np.float64)
        processed = self._preprocess(raw)
        X = processed.reshape(1, -1)

        # Get probability
        fraud_score = float(self.model.predict_proba(X)[0, 1])

        # Decision
        if fraud_score >= self.threshold_block:
            decision = Decision.BLOCK
        elif fraud_score >= self.threshold_review:
            decision = Decision.REVIEW
        else:
            decision = Decision.LEGIT

        # Feature contributions
        top_features = self._get_top_features(X)

        return fraud_score, decision, top_features

    def _get_top_features(
        self, X: np.ndarray, top_k: int = 5
    ) -> list[FeatureContribution]:
        """Get top contributing features for this prediction."""
        if self.use_shap and self.shap_explainer is not None:
            return self._shap_features(X, top_k)
        return self._native_features(top_k)

    def _shap_features(
        self, X: np.ndarray, top_k: int
    ) -> list[FeatureContribution]:
        """Per-instance SHAP values."""
        import shap
        shap_values = self.shap_explainer.shap_values(X)
        # For binary classification, shap_values may be a list [class0, class1]
        if isinstance(shap_values, list):
            sv = shap_values[1][0]  # class 1 (fraud)
        else:
            sv = shap_values[0]

        # Sort by absolute contribution
        indices = np.argsort(np.abs(sv))[::-1][:top_k]
        return [
            FeatureContribution(
                feature=self.feature_names[i],
                importance=round(float(sv[i]), 4),
            )
            for i in indices
        ]

    def _native_features(self, top_k: int) -> list[FeatureContribution]:
        """Global XGBoost feature importances (gain-based)."""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_k]
        return [
            FeatureContribution(
                feature=self.feature_names[i],
                importance=round(float(importances[i]), 4),
            )
            for i in indices
        ]


# Singleton instance
predictor = FraudPredictor()
