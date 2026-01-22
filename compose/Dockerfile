# Qwen3-VL Docker - Based on vLLM for optimized GPU inference
# Uses vllm-openai base which has CUDA, PyTorch, and vLLM pre-configured

FROM vllm/vllm-openai:v0.11.0 AS base

# Clear the default entrypoint from vllm image
ENTRYPOINT []

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    postgresql-client \
    dos2unix \
    && rm -rf /var/lib/apt/lists/*

# Install additional Python dependencies for Qwen3-VL and Parakeet TDT
# Note: Don't upgrade transformers - vLLM 0.11.0 ships with a compatible version
RUN ln -sf /usr/bin/python3 /usr/bin/python && pip install --no-cache-dir \
    qwen-vl-utils==0.0.14 \
    torchcodec==0.7 \
    gradio==5.49.1 \
    accelerate \
    && rm -rf /root/.cache/pip

# Install NeMo toolkit for Parakeet TDT ASR
# NeMo is large, so we install it separately with minimal extras
RUN pip install --no-cache-dir \
    'nemo_toolkit[asr]>=2.2.0' \
    ffmpeg-python==0.2.0 \
    soundfile \
    nvidia-ml-py3==7.352.0 \
    && rm -rf /root/.cache/pip

# Upgrade transformers after NeMo install (NeMo downgrades it, but vLLM/Qwen3-VL needs >=4.55)
RUN pip install --no-cache-dir 'transformers>=4.55.2' && rm -rf /root/.cache/pip

# Copy entrypoint and start scripts
COPY ./compose/entrypoint.sh /entrypoint
COPY ./compose/start.sh /start
RUN dos2unix /entrypoint /start && chmod +x /entrypoint /start

# Create non-root user
RUN useradd -u 1000 -m appuser

ENTRYPOINT ["/entrypoint"]
CMD ["/start"]
