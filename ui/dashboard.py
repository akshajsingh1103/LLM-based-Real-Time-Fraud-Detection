"""
Streamlit dashboard for the Fraud Analysis Copilot.

Displays live transaction decisions, allows filtering and drill-down,
shows LLM explanations, and provides analyst feedback actions.

Usage:
    streamlit run ui/dashboard.py
"""

import json
import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from storage.db import (
    get_recent_decisions,
    get_stats,
    get_transaction,
    init_db,
    update_analyst_feedback,
    update_explanation,
)

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Analysis Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Initialize DB ────────────────────────────────────────────
init_db()

# ── Custom Styling ───────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container { padding-top: 1rem; }
    .decision-BLOCK { color: #ff4444; font-weight: bold; }
    .decision-REVIEW { color: #ffaa00; font-weight: bold; }
    .decision-LEGIT { color: #44bb44; font-weight: bold; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .stDataFrame { font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Sidebar ──────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.title("🛡️ Fraud Copilot")
    st.sidebar.markdown("---")

    # Decision filter
    decision_filter = st.sidebar.selectbox(
        "Filter by Decision",
        ["ALL", "BLOCK", "REVIEW", "LEGIT"],
        index=0,
    )

    # Time window
    minutes_window = st.sidebar.slider(
        "Time Window (minutes)",
        min_value=1,
        max_value=1440,
        value=60,
        step=5,
    )

    # Result limit
    result_limit = st.sidebar.slider(
        "Max Results",
        min_value=10,
        max_value=500,
        value=100,
        step=10,
    )

    # Auto-refresh
    auto_refresh = st.sidebar.checkbox("Auto-refresh (5s)", value=False)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Quick Stats")
    stats = get_stats()
    st.sidebar.metric("Total Scored", f"{stats['total_transactions']:,}")
    for dec, cnt in stats.get("by_decision", {}).items():
        color = {"BLOCK": "🔴", "REVIEW": "🟡", "LEGIT": "🟢"}.get(dec, "⚪")
        st.sidebar.metric(f"{color} {dec}", f"{cnt:,}")

    return decision_filter, minutes_window, result_limit, auto_refresh


# ── Main Content ─────────────────────────────────────────────
def render_header():
    st.title("🛡️ Fraud Analysis Copilot")
    st.caption("Real-time credit card fraud detection with AI-powered explanations")


def render_metrics_row(decisions: list[dict]):
    """Top-level KPI cards."""
    if not decisions:
        return

    col1, col2, col3, col4 = st.columns(4)

    total = len(decisions)
    blocks = sum(1 for d in decisions if d["decision"] == "BLOCK")
    reviews = sum(1 for d in decisions if d["decision"] == "REVIEW")
    avg_score = sum(d.get("fraud_score", 0) or 0 for d in decisions) / max(total, 1)

    col1.metric("Transactions", f"{total:,}")
    col2.metric("🔴 Blocked", f"{blocks:,}")
    col3.metric("🟡 Review", f"{reviews:,}")
    col4.metric("Avg Score", f"{avg_score:.4f}")


def render_transaction_table(decisions: list[dict]):
    """Main transaction list."""
    if not decisions:
        st.info("No transactions found. Start the streaming pipeline to see data.")
        return

    import pandas as pd

    # Build display dataframe
    rows = []
    for d in decisions:
        rows.append(
            {
                "Transaction ID": d["transaction_id"],
                "Amount": f"${d.get('amount', 0):.2f}",
                "Fraud Score": d.get("fraud_score", 0),
                "Decision": d["decision"],
                "True Label": "Fraud" if d.get("true_label") == 1 else "Legit" if d.get("true_label") == 0 else "—",
                "Analyst": d.get("analyst_override") or "—",
                "Time": d.get("created_at", ""),
            }
        )

    df = pd.DataFrame(rows)

    # Color-code the fraud score column
    def color_score(val):
        if val >= 0.5:
            return "background-color: rgba(255, 68, 68, 0.3)"
        elif val >= 0.3:
            return "background-color: rgba(255, 170, 0, 0.3)"
        return ""

    def color_decision(val):
        colors = {"BLOCK": "color: #ff4444", "REVIEW": "color: #ffaa00", "LEGIT": "color: #44bb44"}
        return colors.get(val, "")

    styled = df.style.applymap(color_score, subset=["Fraud Score"])
    styled = styled.applymap(color_decision, subset=["Decision"])

    st.dataframe(
        styled,
        use_container_width=True,
        height=400,
    )

    return df


def render_detail_panel(decisions: list[dict]):
    """Detail view for a selected transaction."""
    st.markdown("---")
    st.subheader("📋 Transaction Details")

    if not decisions:
        return

    txn_ids = [d["transaction_id"] for d in decisions]
    selected_id = st.selectbox("Select Transaction", txn_ids)

    if not selected_id:
        return

    txn = get_transaction(selected_id)
    if not txn:
        st.warning("Transaction not found.")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        # Score and decision
        score = txn.get("fraud_score", 0)
        decision = txn.get("decision", "—")

        score_color = "#ff4444" if score >= 0.5 else "#ffaa00" if score >= 0.3 else "#44bb44"
        st.markdown(
            f"**Fraud Score:** <span style='color:{score_color}; font-size:1.5em'>"
            f"{score:.6f}</span> → **{decision}**",
            unsafe_allow_html=True,
        )

        st.markdown(f"**Amount:** ${txn.get('amount', 0):.2f}")
        st.markdown(f"**Time Value:** {txn.get('time_val', 0):.2f}")

        true_label = txn.get("true_label")
        if true_label is not None:
            label_text = "🔴 FRAUD" if true_label == 1 else "🟢 LEGIT"
            st.markdown(f"**True Label:** {label_text}")

        # Top features
        top_features_json = txn.get("top_features_json")
        if top_features_json:
            try:
                features = json.loads(top_features_json)
                st.markdown("**Top Features:**")
                import pandas as pd
                feat_df = pd.DataFrame(features)
                if not feat_df.empty:
                    st.bar_chart(feat_df.set_index("feature")["importance"])
            except (json.JSONDecodeError, KeyError):
                pass

    with col2:
        # Explanation (Part B)
        explanation = txn.get("explanation")
        if explanation:
            st.markdown("### 🤖 AI Explanation")
            st.markdown(explanation)
        elif decision in ("REVIEW", "BLOCK"):
            st.info("No AI explanation yet. Start the LLM service to generate explanations.")

        # Latency info
        enqueue_time = txn.get("enqueue_time")
        score_time = txn.get("score_time")
        persist_time = txn.get("persist_time")
        if enqueue_time and persist_time:
            try:
                latency = float(persist_time) - float(enqueue_time)
                st.metric("E2E Latency", f"{latency*1000:.0f} ms")
            except (ValueError, TypeError):
                pass


def render_analyst_actions(decisions: list[dict]):
    """Analyst override and feedback panel."""
    st.markdown("---")
    st.subheader("👤 Analyst Actions")

    if not decisions:
        return

    txn_ids = [d["transaction_id"] for d in decisions]
    selected_id = st.selectbox("Transaction to Review", txn_ids, key="analyst_select")

    if not selected_id:
        return

    col1, col2 = st.columns(2)

    with col1:
        override = st.selectbox(
            "Override Decision",
            [None, "approve", "block", "review", "false_positive", "confirmed_fraud"],
            key="override",
        )

    with col2:
        notes = st.text_area("Analyst Notes", key="notes", height=100)

    if st.button("Submit Feedback", type="primary"):
        if override or notes:
            success = update_analyst_feedback(
                selected_id,
                analyst_override=override,
                analyst_notes=notes if notes else None,
            )
            if success:
                st.success(f"Feedback saved for {selected_id}")
            else:
                st.error("Transaction not found")
        else:
            st.warning("Please select an override or add notes")


# ── LLM Explanation Trigger (Part B) ────────────────────────
def render_explain_button(txn_id: str):
    """Button to trigger LLM explanation for a specific transaction."""
    llm_url = os.getenv("LLM_SERVICE_URL", "http://localhost:8001")

    if st.button(f"🤖 Generate Explanation", key=f"explain_{txn_id}"):
        txn = get_transaction(txn_id)
        if not txn:
            st.error("Transaction not found")
            return

        try:
            import httpx

            payload = {
                "transaction_id": txn["transaction_id"],
                "fraud_score": txn["fraud_score"],
                "decision": txn["decision"],
                "amount": txn["amount"],
                "time_val": txn["time_val"],
                "features": json.loads(txn.get("features_json", "{}")),
                "top_features": json.loads(txn.get("top_features_json", "[]")),
            }

            with st.spinner("Generating explanation..."):
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(f"{llm_url}/explain", json=payload)
                    resp.raise_for_status()
                    result = resp.json()

                explanation = result.get("explanation", "No explanation generated.")
                update_explanation(txn_id, explanation)
                st.markdown("### 🤖 AI Explanation")
                st.markdown(explanation)

        except Exception as e:
            st.error(f"Failed to generate explanation: {e}")
            st.info("Make sure the LLM service is running: uvicorn llm_service.explain:app --port 8001")


# ── Main App ─────────────────────────────────────────────────
def main():
    render_header()

    decision_filter, minutes_window, result_limit, auto_refresh = render_sidebar()

    # Fetch data
    filter_val = decision_filter if decision_filter != "ALL" else None
    decisions = get_recent_decisions(
        limit=result_limit,
        decision_filter=filter_val,
        minutes_window=minutes_window,
    )

    render_metrics_row(decisions)
    render_transaction_table(decisions)
    render_detail_panel(decisions)

    # Explanation trigger for suspicious transactions
    suspicious = [d for d in decisions if d["decision"] in ("REVIEW", "BLOCK")]
    if suspicious:
        st.markdown("---")
        st.subheader("🔍 Suspicious Transactions")
        for txn in suspicious[:5]:
            with st.expander(
                f"{txn['transaction_id']} — "
                f"Score: {txn.get('fraud_score', 0):.4f} — "
                f"${txn.get('amount', 0):.2f}"
            ):
                render_explain_button(txn["transaction_id"])

    render_analyst_actions(decisions)

    # Auto-refresh
    if auto_refresh:
        import time
        time.sleep(5)
        st.rerun()


if __name__ == "__main__":
    main()
else:
    main()
