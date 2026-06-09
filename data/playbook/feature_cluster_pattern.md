# Feature Cluster Pattern

## Pattern Description
Fraud transactions often share similar patterns in PCA-transformed components (V1-V28).
Clusters of transactions with similar anomalous feature signatures may indicate organized fraud campaigns.

## Key Indicators
- Strong negative values in V14 (one of the strongest fraud indicators in this dataset)
- Strong negative values in V12 and V10
- Unusual positive values in V4 and V11
- Multiple V-features simultaneously deviating beyond ±3 standard deviations

## Common Fraud Feature Signatures
Based on analysis of the training data:
1. **Signature A**: V14 < -5, V12 < -3, V10 < -3 → high-confidence fraud cluster
2. **Signature B**: V4 > 3, V11 > 3, V14 < -3 → moderate-confidence fraud cluster
3. **Signature C**: V3 < -5, V14 < -4, Amount > $100 → amount-driven fraud

## Risk Assessment
- Transactions matching known fraud cluster signatures should be flagged for review
- The more features that deviate simultaneously, the higher the fraud likelihood
- Isolated single-feature deviations are less concerning

## Recommended Actions
- Match incoming transaction features against known cluster signatures
- If 3+ V-features match a known fraud signature: recommend BLOCK
- If 1-2 features match: recommend REVIEW
- Document new cluster patterns as they emerge from analyst feedback
