# Velocity Pattern (Time-Based Anomaly)

## Pattern Description
Multiple transactions occurring in rapid succession or at unusual times.
The dataset's 'Time' column represents seconds elapsed since the first transaction,
spanning approximately 48 hours.

## Indicators
- Clusters of transactions with very close Time values (within seconds of each other)
- Transactions occurring during off-peak hours (mapped from the Time column)
- Sudden change in transaction frequency for a pattern segment

## Time-Based Analysis
Since the dataset covers ~48 hours of transactions:
- **Night/early morning transactions** (hours 0-6, 24-30): lower volume, higher fraud rate
- **Peak hours** (hours 9-18, 33-42): higher volume, lower fraud rate
- **Transitions** between periods can show interesting patterns

## Risk Assessment
- Night-time transactions have historically higher fraud rates in this dataset
- Rapid successive transactions may indicate automated fraud (card testing)
- However, the Time column alone is a weak predictor — always combine with feature analysis

## Recommended Actions
- Flag transactions during off-peak hours for additional scrutiny
- If multiple alerts fire within a short time window: escalate to batch review
- Monitor for patterns of repeated similar-amount transactions (possible card testing)
- Consider time-of-day as a secondary signal alongside model score

## Limitations
- The Time column is anonymized (elapsed seconds, not actual timestamps)
- We cannot determine actual day-of-week or seasonality
- Cardholder-level velocity analysis is not possible with this dataset
