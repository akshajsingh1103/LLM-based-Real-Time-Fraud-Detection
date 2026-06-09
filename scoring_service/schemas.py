"""
Pydantic schemas for the scoring service API.
"""

from enum import Enum
from pydantic import BaseModel, Field


class Decision(str, Enum):
    LEGIT = "LEGIT"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class TransactionInput(BaseModel):
    """Input schema for a single transaction to score."""

    Time: float = Field(..., description="Seconds elapsed since first transaction")
    Amount: float = Field(..., description="Transaction amount")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0

    def to_feature_array(self) -> list[float]:
        """Convert to ordered feature array matching training order."""
        return [
            self.Time, self.V1, self.V2, self.V3, self.V4, self.V5,
            self.V6, self.V7, self.V8, self.V9, self.V10, self.V11,
            self.V12, self.V13, self.V14, self.V15, self.V16, self.V17,
            self.V18, self.V19, self.V20, self.V21, self.V22, self.V23,
            self.V24, self.V25, self.V26, self.V27, self.V28, self.Amount,
        ]


class FeatureContribution(BaseModel):
    """A single feature's contribution to the fraud score."""
    feature: str
    importance: float


class ScoringResponse(BaseModel):
    """Output schema for the scoring endpoint."""

    fraud_score: float = Field(..., ge=0.0, le=1.0, description="Probability of fraud")
    decision: Decision = Field(..., description="Classification decision")
    top_features: list[FeatureContribution] = Field(
        default_factory=list,
        description="Top contributing features for this prediction",
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"
    model_loaded: bool = False
