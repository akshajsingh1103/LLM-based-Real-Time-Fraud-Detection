#!/usr/bin/env bash
# ============================================================
# Fraud Analysis Copilot — Run All Services
# ============================================================
# Usage:
#   chmod +x scripts/run_all.sh
#   ./scripts/run_all.sh
#
# Prerequisites:
#   - Docker installed and running
#   - Python 3.11+ with requirements installed
#   - Model trained (python -m training.train)
#   - .env file configured (copy from .env.example)
# ============================================================

set -e

echo "============================================"
echo " Fraud Analysis Copilot — Starting Services"
echo "============================================"

# Load environment
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
    echo "[✓] Loaded .env"
else
    echo "[!] No .env file found. Copy .env.example to .env and configure it."
    exit 1
fi

# Check for model
if [ ! -f models/model.pkl ]; then
    echo "[!] Model not found. Training..."
    python -m training.train
    python -m training.evaluate
    echo "[✓] Model trained"
fi

# Start Redpanda (Kafka)
echo ""
echo "[1/5] Starting Redpanda (Kafka-compatible streaming)..."
docker-compose up -d redpanda
echo "     Waiting for Redpanda to be healthy..."
sleep 10
echo "[✓] Redpanda started"

# Start Scoring Service
echo ""
echo "[2/5] Starting Scoring Service (FastAPI)..."
uvicorn scoring_service.app:app --host 0.0.0.0 --port 8000 &
SCORING_PID=$!
sleep 3
echo "[✓] Scoring service started (PID: $SCORING_PID)"

# Start LLM Service
echo ""
echo "[3/5] Starting LLM Service..."
uvicorn llm_service.explain:app --host 0.0.0.0 --port 8001 &
LLM_PID=$!
sleep 2
echo "[✓] LLM service started (PID: $LLM_PID)"

# Start Consumer
echo ""
echo "[4/5] Starting Kafka Consumer..."
python -m streaming.consumer &
CONSUMER_PID=$!
sleep 2
echo "[✓] Consumer started (PID: $CONSUMER_PID)"

# Start Dashboard
echo ""
echo "[5/5] Starting Streamlit Dashboard..."
streamlit run ui/dashboard.py --server.port 8501 &
UI_PID=$!
sleep 3
echo "[✓] Dashboard started (PID: $UI_PID)"

echo ""
echo "============================================"
echo " All services running!"
echo "============================================"
echo ""
echo " Dashboard:        http://localhost:8501"
echo " Scoring Service:  http://localhost:8000/docs"
echo " LLM Service:      http://localhost:8001/docs"
echo " Redpanda Console: http://localhost:8080 (if monitoring profile enabled)"
echo ""
echo " To start producing transactions:"
echo "   python -m streaming.producer"
echo ""
echo " Press Ctrl+C to stop all services"

# Trap and cleanup
cleanup() {
    echo ""
    echo "Shutting down services..."
    kill $SCORING_PID $LLM_PID $CONSUMER_PID $UI_PID 2>/dev/null || true
    docker-compose down
    echo "All services stopped."
}

trap cleanup EXIT INT TERM

# Wait
wait
