# High Amount Anomaly

## Pattern Description
Transaction amount is significantly higher than the typical range observed in the dataset.

## Indicators
- Amount exceeds $500 (top ~0.1% of transactions in the dataset)
- Amount exceeds 3 standard deviations above the mean (~$88)
- Combined with unusual PCA component values suggesting deviation from normal spending behavior

## Risk Assessment
- High-amount transactions are disproportionately represented in fraud cases
- The combination of high amount with abnormal feature patterns is a strong fraud signal
- However, high amount alone is NOT sufficient — many legitimate large purchases exist

## Recommended Actions
- If model score > 0.7 AND amount > $500: recommend BLOCK
- If model score 0.3-0.7 AND amount > $200: recommend REVIEW with step-up authentication
- Cross-reference with the velocity of recent transactions if possible

## Caveats
- The dataset lacks merchant category and cardholder history
- Amount thresholds should be tuned based on cardholder-specific baselines in production
