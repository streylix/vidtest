#!/bin/bash
# Entrypoint wrapper - simplified for vLLM base image

set -e

# Fix ownership of model cache directories (run as root initially)
mkdir -p /models/.cache/hub 2>/dev/null || true
chown -R 1000:1000 /models/.cache 2>/dev/null || true

# Fix /app permissions
chown -R 1000:1000 /app 2>/dev/null || true

# Execute the start script directly (vLLM image runs as root by default)
exec "$@"
