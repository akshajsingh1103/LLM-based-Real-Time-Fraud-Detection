# 🛡️ Fraud Analysis Copilot

A production-style fraud detection system combining a **classical ML streaming pipeline** with an **LLM + RAG analyst copilot** for credit card transaction analysis.

## Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        DS[("creditcard.csv<br/>284,807 txns")]
        PB[("Fraud Playbook<br/>Pattern docs")]
    end

    subgraph "Part A — Classical Pipeline"
        TR["training/<br/>XGBoost + LogReg"] --> MODEL["models/<br/>model.pkl"]
        DS --> TR
        PROD["producer.py<br/>Kafka replay"] -->|"topic: transactions"| CONS["consumer.py<br/>Score & persist"]
        CONS -->|"POST /score"| SCORE["FastAPI<br/>Scoring Service<br/>:8000"]
        SCORE --> MODEL
        CONS -->|"SQLite"| DB[("fraud_decisions.db")]
        CONS -->|"topic: alerts"| ALERTS["Suspicious<br/>transactions"]
    end

    subgraph "Part B — LLM + RAG Copilot"
        ALERTS --> LLM_SVC["FastAPI<br/>LLM Service<br/>:8001"]
        LLM_SVC --> RAG["Retriever"]
        RAG --> CHROMA[("ChromaDB<br/>cases + patterns")]
        LLM_SVC --> PROV["LLM Provider<br/>Groq / OpenAI / Ollama"]
    end

    subgraph "Dashboard"
        UI["Streamlit<br/>:8501"]
        UI --> DB
        UI --> SCORE
        UI --> LLM_SVC
    end
```

## Features

### Part A — Classical Pipeline
- **XGBoost fraud model** trained on 284,807 transactions (492 frauds)
- **Imbalance handling** via `scale_pos_weight` + threshold tuning
- **FastAPI scoring service** with sub-50ms latency
- **Kafka streaming** (via Redpanda) with configurable TPS
- **End-to-end latency tracking** at every pipeline stage
- **SQLite persistence** with analyst feedback support

### Part B — LLM + RAG Copilot
- **Case card generation** from historical fraud/legit transactions
- **ChromaDB vector store** with `all-MiniLM-L6-v2` embeddings
- **Fraud playbook** — curated pattern documents for RAG context
- **LLM explanations** — plain-English analysis with recommended actions
- **Rule suggestion** — LLM-proposed detection rules (not auto-deployed)
- **Analyst Q&A** — ask questions about recent fraud decisions
- **Swappable LLM backends** — Groq (default), OpenAI, Ollama

---

## Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- (Optional) Kaggle account for dataset download

### 1. Clone & Install

```bash
cd llm-fraud-detection
pip install -r requirements.txt
```

### 2. Download Dataset

**Automated (recommended):**
```bash
python scripts/download_dataset.py
```

**Manual fallback:**
1. Download from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Place `creditcard.csv` at `data/raw/creditcard.csv`

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys (GROQ_API_KEY, etc.)
```

### 4. Train the Model

```bash
python -m training.train
python -m training.evaluate
```

### 5. Start Infrastructure

```bash
# Start Redpanda (Kafka-compatible)
docker-compose up -d redpanda
```

### 6. Start Services

**Terminal 1 — Scoring Service:**
```bash
uvicorn scoring_service.app:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — LLM Service (Part B):**
```bash
uvicorn llm_service.explain:app --host 0.0.0.0 --port 8001
```

**Terminal 3 — Consumer:**
```bash
python -m streaming.consumer
```

**Terminal 4 — Producer (starts the data stream):**
```bash
python -m streaming.producer
```

**Terminal 5 — Dashboard:**
```bash
streamlit run ui/dashboard.py
```

### 7. Build RAG Index (Part B)

```bash
python -m rag.build_case_cards
python -m rag.build_index
```

---

## Service Endpoints

| Service | URL | Description |
|---------|-----|-------------|
| Scoring API | http://localhost:8000/docs | FastAPI Swagger UI |
| Scoring Health | http://localhost:8000/health | Health check |
| LLM API | http://localhost:8001/docs | LLM service Swagger UI |
| Dashboard | http://localhost:8501 | Streamlit UI |
| Redpanda Console | http://localhost:8080 | Kafka monitoring (optional) |

## API Examples

### Score a Transaction
```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"Time": 0, "Amount": 149.62, "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10, "V9": -0.26, "V10": -0.17, "V11": 1.61, "V12": 1.07, "V13": 0.49, "V14": -0.14, "V15": 0.64, "V16": 0.46, "V17": -0.11, "V18": -0.18, "V19": -0.15, "V20": -0.07, "V21": -0.23, "V22": -0.64, "V23": 0.07, "V24": -0.38, "V25": -0.07, "V26": -0.07, "V27": 0.13, "V28": -0.02}'
```

### Get LLM Explanation
```bash
curl -X POST http://localhost:8001/explain \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "txn-abc123", "fraud_score": 0.87, "decision": "BLOCK", "amount": 499.99, "time_val": 45678, "features": {"V1": -5.2, "V14": -8.1, "Amount": 499.99}, "top_features": [{"feature": "V14", "importance": 0.45}]}'
```

---

## Project Structure

```
llm-fraud-detection/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml
├── Dockerfile.scoring
├── Dockerfile.llm
├── Dockerfile.ui
│
├── data/
│   ├── raw/                    # creditcard.csv goes here
│   ├── processed/              # Generated case cards
│   ├── playbook/               # Fraud pattern documents
│   └── chroma_db/              # ChromaDB persistent storage
│
├── models/                     # Trained model artifacts
├── reports/                    # Evaluation reports
│
├── training/
│   ├── features.py             # Data loading & preprocessing
│   ├── train.py                # Model training pipeline
│   └── evaluate.py             # Evaluation metrics
│
├── scoring_service/
│   ├── app.py                  # FastAPI application
│   ├── schemas.py              # Pydantic models
│   └── predictor.py            # Model inference logic
│
├── streaming/
│   ├── producer.py             # Kafka transaction replay
│   └── consumer.py             # Score, persist, alert
│
├── storage/
│   ├── schema.sql              # Database schema
│   └── db.py                   # SQLite data access layer
│
├── rag/
│   ├── serializer.py           # Transaction → text conversion
│   ├── build_case_cards.py     # Generate case cards
│   ├── build_index.py          # Build ChromaDB index
│   └── retriever.py            # Query vector store
│
├── llm_service/
│   ├── explain.py              # FastAPI LLM endpoints
│   ├── prompts.py              # Prompt templates
│   ├── provider.py             # LLM backend abstraction
│   └── suggest_rule.py         # Rule suggestion logic
│
├── ui/
│   └── dashboard.py            # Streamlit dashboard
│
└── scripts/
    ├── download_dataset.py     # Dataset download helper
    └── run_all.sh              # Start all services
```

---

## Configuration

All configuration is via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `groq` | LLM backend: groq, openai, ollama |
| `GROQ_API_KEY` | — | Groq API key |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:19092` | Kafka broker address |
| `SCORING_SERVICE_URL` | `http://localhost:8000` | Scoring service URL |
| `PRODUCER_TPS` | `50` | Transaction replay rate |
| `FRAUD_THRESHOLD` | `0.5` | Score ≥ this → BLOCK |
| `REVIEW_THRESHOLD` | `0.3` | Score ≥ this → REVIEW |
| `USE_SHAP` | `false` | Enable per-instance SHAP |
| `DATABASE_PATH` | `data/fraud_decisions.db` | SQLite file path |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | XGBoost + scikit-learn |
| API | FastAPI + Uvicorn |
| Streaming | Redpanda (Kafka-compatible) |
| Vector DB | ChromaDB + sentence-transformers |
| LLM | Groq / OpenAI / Ollama |
| Database | SQLite (WAL mode) |
| Dashboard | Streamlit |
| Infra | Docker Compose |

---

## Assumptions & Limitations

- **v1 scope**: Single-model pipeline, no ensemble or multi-model comparison
- **Dataset**: PCA-anonymized features — no merchant/cardholder/geographic data
- **SQLite**: Sufficient for demo; swap to PostgreSQL for production scale
- **SHAP**: Disabled by default for latency; enable with `USE_SHAP=true`
- **LLM explanations**: Quality depends on the chosen model and context window
- **No authentication**: Services run without auth in v1
