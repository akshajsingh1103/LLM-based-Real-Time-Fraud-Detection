# High Confidence from Few Features

## Pattern Description
The model assigns a high fraud score, but the prediction is driven by a very small number
of features (1-3) contributing disproportionate importance. This can indicate either a strong
clear-cut fraud signal or potential model over-reliance on a narrow signal.

## Indicators
- Top 1-2 features account for >70% of the model's prediction importance
- Remaining features show normal/average values
- Fraud score > 0.7

## Interpretation
- **Likely fraud**: When the dominant feature matches known fraud signatures (e.g., V14 strongly negative)
- **Review needed**: When the dominant feature is less commonly associated with fraud
- **Possible false positive**: When the feature magnitude is high but amount and other context are benign

## Risk Assessment
- High-confidence single-feature predictions carry both high precision and some false positive risk
- These cases benefit most from analyst review and LLM context generation
- Track false positive rate for single-feature-driven predictions over time

## Recommended Actions
- If the dominant feature is V14, V12, or V10 with known fraud direction: trust the model
- If the dominant feature is unusual (V24, V25, etc.): recommend manual REVIEW
- Generate LLM explanation to surface which feature is driving the decision
- Log analyst override rate for these cases to improve future calibration
