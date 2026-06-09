# Borderline Review Cases

## Pattern Description
Transactions with model fraud scores near the decision threshold (0.3-0.5).
These are the most uncertain cases and benefit most from analyst review and contextual analysis.

## Indicators
- Fraud score between REVIEW_THRESHOLD (0.3) and BLOCK_THRESHOLD (0.5)
- Mixed signals: some features suggest fraud, others suggest legitimate behavior
- Feature importance is spread across many features rather than concentrated

## Interpretation
- The model is genuinely uncertain — this is NOT a model failure but an expected outcome
  for ambiguous transactions
- These cases are where analyst expertise adds the most value
- Historical similar cases can provide the best guidance

## Risk Assessment
- Borderline cases have the highest false positive AND false negative rates
- Blocking all borderline cases would significantly increase false positives
- Approving all borderline cases would miss some true fraud

## Recommended Actions
1. **Always generate LLM explanation** for borderline cases
2. **Retrieve similar historical cases** — how were similar transactions ultimately classified?
3. **Step-up authentication** if the payment channel supports it
4. **Manual review** if the amount exceeds a context-dependent threshold
5. **Never auto-block** borderline cases without additional context

## Analyst Guidelines
- When reviewing borderline cases, consider:
  - Does the amount seem unusual for the pattern?
  - Do the top features match known fraud signatures at weaker intensity?
  - Were similar past cases ultimately confirmed as fraud or legitimate?
  - Is there a recent uptick in similar borderline cases (possible new fraud pattern)?
