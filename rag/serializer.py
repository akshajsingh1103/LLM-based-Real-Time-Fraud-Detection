"""
Transaction serializer for RAG case cards.

Converts raw transaction data into compact text descriptions
faithful to the actual dataset columns (Time, Amount, V1-V28).
"""


def amount_bucket(amount: float) -> str:
    """Categorize transaction amount into human-readable bucket."""
    if amount < 10:
        return "very low (<$10)"
    elif amount < 50:
        return "low ($10-$50)"
    elif amount < 200:
        return "medium ($50-$200)"
    elif amount < 1000:
        return "high ($200-$1000)"
    else:
        return f"very high (${amount:,.2f})"


def time_bucket(time_val: float) -> str:
    """
    Categorize time into approximate period.
    Time is seconds elapsed since first transaction in dataset (~48 hours).
    """
    hours = (time_val / 3600) % 24
    if 6 <= hours < 12:
        return "morning"
    elif 12 <= hours < 17:
        return "afternoon"
    elif 17 <= hours < 22:
        return "evening"
    else:
        return "night/early morning"


def get_top_signals(
    features: dict, top_k: int = 5
) -> list[tuple[str, float]]:
    """
    Identify the strongest contributing features by absolute magnitude.
    High absolute values in PCA-transformed features indicate unusual patterns.
    """
    v_features = {k: v for k, v in features.items() if k.startswith("V")}
    sorted_features = sorted(
        v_features.items(), key=lambda x: abs(x[1]), reverse=True
    )
    return sorted_features[:top_k]


def serialize_transaction(
    features: dict,
    fraud_score: float | None = None,
    decision: str | None = None,
    label: int | None = None,
    top_features: list[dict] | None = None,
) -> str:
    """
    Serialize a transaction into a compact text card for embedding.

    Args:
        features: Dict with keys Time, Amount, V1..V28
        fraud_score: Model prediction score (optional)
        decision: Model decision (optional)
        label: True label 0/1 (optional)
        top_features: Top feature contributions from model (optional)

    Returns:
        Human-readable text summary of the transaction
    """
    amount = features.get("Amount", 0)
    time_val = features.get("Time", 0)

    parts = [
        f"Transaction: amount {amount_bucket(amount)} (${amount:.2f}), "
        f"time period {time_bucket(time_val)}."
    ]

    # Strongest signals from PCA features
    signals = get_top_signals(features)
    if signals:
        signal_strs = [
            f"{name}={val:+.3f}" for name, val in signals
        ]
        parts.append(f"Strongest feature signals: {', '.join(signal_strs)}.")

        # Anomaly description based on magnitude
        max_abs = max(abs(v) for _, v in signals)
        if max_abs > 5:
            parts.append("Extreme deviation detected in PCA components — highly anomalous pattern.")
        elif max_abs > 3:
            parts.append("Notable deviation in PCA components — moderately unusual pattern.")
        elif max_abs > 2:
            parts.append("Mild deviation in PCA components.")

    # Model outputs
    if fraud_score is not None:
        parts.append(f"Model fraud score: {fraud_score:.4f}.")
        if decision:
            parts.append(f"Decision: {decision}.")

    # Top model features
    if top_features:
        feat_strs = [
            f"{f.get('feature', '?')} ({f.get('importance', 0):.3f})"
            for f in top_features[:3]
        ]
        parts.append(f"Key contributing features: {', '.join(feat_strs)}.")

    # True label
    if label is not None:
        parts.append(f"Ground truth: {'FRAUD' if label == 1 else 'LEGITIMATE'}.")

    return " ".join(parts)


def serialize_for_llm(
    features: dict,
    fraud_score: float,
    decision: str,
    top_features: list[dict],
) -> str:
    """
    Create a detailed serialization for LLM prompting.
    More verbose than embedding version.
    """
    amount = features.get("Amount", 0)
    time_val = features.get("Time", 0)

    lines = [
        "=== Transaction Summary ===",
        f"Amount: ${amount:.2f} ({amount_bucket(amount)})",
        f"Time Period: {time_bucket(time_val)} (raw time: {time_val:.0f}s)",
        f"Model Fraud Score: {fraud_score:.6f}",
        f"Model Decision: {decision}",
        "",
        "--- Top Contributing Features ---",
    ]

    for i, feat in enumerate(top_features[:5], 1):
        lines.append(
            f"  {i}. {feat.get('feature', '?')}: "
            f"importance={feat.get('importance', 0):.4f}"
        )

    # All PCA features with notable deviations
    lines.append("")
    lines.append("--- Notable PCA Deviations (|value| > 2) ---")
    notable = [
        (k, v)
        for k, v in features.items()
        if k.startswith("V") and abs(v) > 2
    ]
    notable.sort(key=lambda x: abs(x[1]), reverse=True)
    for name, val in notable[:10]:
        direction = "↑" if val > 0 else "↓"
        lines.append(f"  {name}: {val:+.3f} {direction}")

    if not notable:
        lines.append("  (no extreme deviations)")

    return "\n".join(lines)
