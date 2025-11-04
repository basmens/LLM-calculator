#!/usr/bin/env bash
set -euo pipefail

# Start the NATS worker in background so it can handle request/reply
echo "Starting addition NATS worker in background..."
python worker.py &
WORKER_PID=$!

# Start the FastAPI HTTP server in foreground so container stays alive
echo "Starting FastAPI (uvicorn) server..."
exec uvicorn app:app --host 0.0.0.0 --port 8000

# When uvicorn stops, ensure worker is terminated
trap 'echo "Stopping worker..."; kill ${WORKER_PID} || true' EXIT
