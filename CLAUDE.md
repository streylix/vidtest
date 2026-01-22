# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Video-to-text pipeline API that processes videos through three models:
1. **Parakeet TDT** - NVIDIA's high-accuracy audio transcription with word-level timestamps
2. **BEATs** - Sound effects detection with timestamps
3. **Qwen3-VL** - Visual interpretation using audio context

The system provides both a web interface (Gradio) and REST API endpoint.

## Architecture

### Pipeline Flow
```
Video Input → Parakeet TDT (transcription) → BEATs (sound effects) → Qwen3-VL (visual + context) → Text Output
```

### Key Components
- **Docker**: GPU-enabled container using vLLM base image (`vllm/vllm-openai:v0.11.0`)
- **Gradio Demo**: `app/web_demo_mm.py` - current web interface for Qwen3-VL
- **Django App**: `app/vidtotext/` - API development (to be built)
- **Transcription Engine**: `app/vidtotext/transcription_engine.py` - Parakeet TDT integration
- **Celery Worker**: Background processing for heavy ML tasks
- **Resource Profiler**: `app/vidtotext/resource_profiler.py` - GPU/RAM analysis for model selection

### GPU Memory Management
The resource profiler (`app/vidtotext/resource_profiler.py`) analyzes system resources and recommends:
- Optimal Qwen3-VL model size based on available VRAM
- vLLM parameters: `gpu_memory_utilization`, `max_model_len`, `tensor_parallel_size`
- Multimodal limits: `limit_mm_per_prompt` for video/image processing

## Initial Setup

```bash
# Run the setup script to download all models
./setup_models.sh

# This will:
# 1. Download Parakeet TDT 0.6B v3 (NVIDIA ASR model)
# 2. Download BEATs model (AS2M fine-tuned)
# 3. Analyze your GPU and recommend Qwen3-VL size
# 4. Let you choose which Qwen3-VL model to download
# 5. Save optimized vLLM config to models/vllm_config.json
```

## Commands

```bash
# Check container status (always do this first)
docker compose ps

# Start services
docker compose up -d

# View logs
docker compose logs -f web
docker compose logs -f worker

# Rebuild after changes
docker compose build --no-cache && docker compose up -d

# Django management
docker compose exec web python manage.py migrate
docker compose exec web python manage.py makemigrations
docker compose exec web python manage.py shell
docker compose exec web python manage.py test vidtotext

# Check GPU access
docker compose exec web nvidia-smi
docker compose exec web python -c "import torch; print(torch.cuda.is_available())"

# Run resource profiler manually
python3 app/vidtotext/resource_profiler.py          # Human-readable output
python3 app/vidtotext/resource_profiler.py --json   # JSON config output
```

## Critical Files

| File | Purpose |
|------|---------|
| `setup_models.sh` | Setup script - downloads Parakeet TDT, BEATs, Qwen3-VL |
| `app/vidtotext/transcription_engine.py` | Parakeet TDT transcription engine with word timestamps |
| `app/vidtotext/resource_profiler.py` | GPU/RAM profiler for optimal model selection |
| `app/web_demo_mm.py` | Gradio demo for Qwen3-VL video summarization |
| `app/core/config/base.py` | Django settings (NOT `app/core/settings.py`) |
| `compose/Dockerfile` | GPU container with vLLM, NeMo, qwen-vl-utils |
| `compose/start.sh` | Container entrypoint - runs Gradio demo |
| `docker-compose.yaml` | Service definitions with GPU passthrough |
| `models/vllm_config.json` | Generated optimal vLLM config (after running setup) |

## Environment

- **Model Paths** (in `./models` mounted to `/models`):
  - Parakeet TDT: `models/huggingface/hub/models--nvidia--parakeet-tdt-0.6b-v3/`
  - BEATs: `models/beats/BEATs_iter3_plus_AS2M.pt`
  - Qwen3-VL: `models/Qwen3-VL-{2B,4B,8B,32B}-Instruct/`
- **Web Port**: 6742 (host) → 8001 (container)
- **GPU**: NVIDIA with CUDA enabled via deploy config
- **Model Cache**: `HF_HOME=/models/huggingface`

## Development Notes

### User Model
Use `settings.AUTH_USER_MODEL` in models, not `get_user_model()` at import time.

### New Apps
Register in `LOCAL_APPS` in `app/core/config/base.py`:
```python
LOCAL_APPS = [
    "vidtotext.apps.VidtotextConfig",
    "users.apps.UsersConfig",
]
```

### Celery Tasks
Create in `app/vidtotext/tasks.py` for background video processing.

### Parakeet TDT Transcription
Use the transcription engine for audio-to-text:
```python
from vidtotext.transcription_engine import transcribe, shutdown_engine

# Transcribe audio/video file
text, transcript_data, timestamped_segments = transcribe(
    audio_file="/path/to/audio.wav",
    chunk_duration=300  # 5 minutes per chunk for long audio
)

# transcript_data contains:
# - 'segments': List of word-level segments with start/end times
# - 'language': Detected language (default 'en')

# timestamped_segments contains display-friendly 30-second segments

# Clean up when done
shutdown_engine()
```

### Parakeet TDT VRAM Requirements
| Model | VRAM | Notes |
|-------|------|-------|
| Parakeet TDT 0.6B | ~2-3GB | Per instance, supports concurrent processing |

**Important**: Parakeet requires 16kHz mono WAV audio. Use ffmpeg to convert:
```bash
ffmpeg -i input.mp4 -ac 1 -ar 16000 output.wav
```

### vLLM Model Loading
Load optimized config from `models/vllm_config.json` (generated by setup script):
```python
import json

# Load optimized config
with open("/models/vllm_config.json") as f:
    config = json.load(f)

model = LLM(
    model=config["model"]["hf_repo"],
    trust_remote_code=True,
    gpu_memory_utilization=config["vllm_settings"]["gpu_memory_utilization"],
    max_model_len=config["vllm_settings"]["max_model_len"],
    tensor_parallel_size=config["vllm_settings"]["tensor_parallel_size"],
    limit_mm_per_prompt=config["vllm_settings"]["limit_mm_per_prompt"],
)
```

### Qwen3-VL VRAM Requirements (BF16)
| Model | Min VRAM | Recommended |
|-------|----------|-------------|
| 2B | 6GB | 8GB |
| 4B | 10GB | 12GB |
| 8B | 18GB | 24GB |
| 32B | 70GB | 80GB |

## TODO: Pipeline Implementation

1. Integrate Parakeet TDT transcription into pipeline
2. Integrate BEATs sound detection into pipeline
3. Build REST API endpoint in `vidtotext` app
4. Implement Celery tasks for async processing
