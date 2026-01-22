#!/bin/bash

set -e

echo "Starting Qwen3-VL Video Summary Demo..."
echo "Model path: ${MODEL_PATH:-/models/Qwen3-VL-4B-Instruct}"

# Run the Gradio demo
if [ -f "/app/web_demo_mm.py" ]; then
  python /app/web_demo_mm.py
else
  echo "ERROR: web_demo_mm.py not found in /app"
  exit 1
fi
