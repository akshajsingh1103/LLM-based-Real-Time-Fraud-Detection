-- ============================================================
-- Fraud Analysis Copilot — Database Schema
-- ============================================================
-- SQLite schema for storing scored transactions and analyst feedback.

CREATE TABLE IF NOT EXISTS transactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id  TEXT UNIQUE NOT NULL,

    -- Raw transaction data
    time_val        REAL,
    amount          REAL,
    features_json   TEXT,           -- Full feature vector as JSON

    -- Model outputs
    fraud_score     REAL,
    decision        TEXT,           -- LEGIT / REVIEW / BLOCK
    top_features_json TEXT,         -- Top feature contributions as JSON

    -- LLM explanation (populated by Part B)
    explanation     TEXT,

    -- True label from dataset (if available)
    true_label      INTEGER,

    -- Analyst feedback
    analyst_override TEXT,          -- approve / block / review / NULL
    analyst_notes   TEXT,

    -- Timing
    enqueue_time    TEXT,
    score_time      TEXT,
    persist_time    TEXT,
    created_at      TEXT DEFAULT (datetime('now'))
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_txn_decision ON transactions(decision);
CREATE INDEX IF NOT EXISTS idx_txn_created ON transactions(created_at);
CREATE INDEX IF NOT EXISTS idx_txn_score ON transactions(fraud_score);
