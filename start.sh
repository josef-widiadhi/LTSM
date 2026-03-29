#!/bin/bash
# SLM Forge startup script
set -e

echo "=== SLM Forge v2.0 ==="
echo "Starting services..."

# Create required dirs
mkdir -p data models chroma_db

# Start app
PYTHONPATH=. uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
