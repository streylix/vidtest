# Video Summary Demo - Qwen3-VL
# Simple interface: video player on right, generate button + summary on left

import os
import gc
import sys
import time
import json
import torch

import gradio as gr
from transformers import AutoProcessor

import re
import subprocess
import tempfile

try:
    from vllm import SamplingParams, LLM
    from vllm.distributed.parallel_state import destroy_model_parallel
    from qwen_vl_utils import process_vision_info
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("Warning: vLLM not available. Install vllm and qwen-vl-utils.")

# Configuration
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Qwen3-VL-4B-Instruct")
VIDEOS_DIR = "/videos"
DEFAULT_PROMPT = "Explain what happens in this video with timestamps in bullet point format."

# Parakeet TDT engine (lazy loaded)
_parakeet_engine = None


def get_available_videos():
    """Scan for available video files"""
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
    videos = []
    if os.path.exists(VIDEOS_DIR):
        for f in os.listdir(VIDEOS_DIR):
            if f.lower().endswith(video_extensions):
                videos.append(os.path.join(VIDEOS_DIR, f))
    return sorted(videos)

# Global model reference and state
model = None
processor = None
model_status = "Not loaded"


def load_parakeet_model():
    """Load the Parakeet TDT model for transcription"""
    global _parakeet_engine

    if _parakeet_engine is not None:
        print("[Parakeet] Model already loaded")
        return _parakeet_engine

    print("[Parakeet] Loading Parakeet TDT model...")

    # Disable PyTorch JIT before importing NeMo
    os.environ['PYTORCH_JIT'] = '0'
    torch.jit._state.disable()
    os.environ['NEMO_DISABLE_CUDA_GRAPH'] = '1'

    import nemo.collections.asr as nemo_asr

    # Set HuggingFace cache directory
    external_hf_dir = "/models/huggingface"
    os.environ['HF_HOME'] = external_hf_dir

    model_name = "nvidia/parakeet-tdt-0.6b-v3"
    print(f"[Parakeet] Loading model: {model_name}")

    _parakeet_engine = nemo_asr.models.ASRModel.from_pretrained(model_name)
    _parakeet_engine = _parakeet_engine.cuda()
    _parakeet_engine.eval()

    print("[Parakeet] Model loaded successfully")
    return _parakeet_engine


def transcribe_video(video_path: str) -> str:
    """
    Transcribe audio from a video file using Parakeet TDT.
    Returns formatted transcription with timestamps.
    """
    global _parakeet_engine

    print(f"[Parakeet] Starting transcription for: {video_path}")

    if not os.path.exists(video_path):
        print(f"[Parakeet] Error: Video file not found: {video_path}")
        return ""

    try:
        # Extract audio from video to 16kHz mono WAV (required by Parakeet)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            audio_path = tmp.name

        print(f"[Parakeet] Extracting audio to {audio_path}...")
        cmd = [
            'ffmpeg', '-y', '-i', video_path,
            '-ac', '1', '-ar', '16000',
            '-vn', audio_path
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=300)
        if result.returncode != 0:
            print(f"[Parakeet] FFmpeg error: {result.stderr.decode()}")
            return ""

        # Load Parakeet model if not already loaded
        parakeet = load_parakeet_model()

        # Transcribe the audio
        print(f"[Parakeet] Transcribing...")
        output = parakeet.transcribe(
            audio=[audio_path],
            return_hypotheses=True,
            verbose=False
        )

        # Clean up temp file
        if os.path.exists(audio_path):
            os.remove(audio_path)

        if not output or len(output) == 0:
            print("[Parakeet] No transcription output")
            return ""

        hyp = output[0]
        full_text = hyp.text if hasattr(hyp, 'text') else str(hyp)

        # Extract word timestamps if available
        words = getattr(hyp, 'words', None)
        timestamps = getattr(hyp, 'timestamp', None)

        if words and timestamps is not None and len(timestamps) > 0:
            timestamps_list = timestamps.cpu().tolist() if hasattr(timestamps, 'cpu') else list(timestamps)
            frame_duration = 0.04  # Parakeet uses 40ms frames

            # Build word-level transcription with each word having its timestamp
            word_entries = []
            print(f"\n[Parakeet] === WORD-LEVEL TRANSCRIPTION ({len(words)} words) ===")
            for i, word in enumerate(words):
                if i < len(timestamps_list):
                    word_time = timestamps_list[i] * frame_duration
                    mins = int(word_time // 60)
                    secs = word_time % 60
                    timestamp_str = f"{mins:02d}:{secs:05.2f}"
                    word_entries.append(f"[{timestamp_str}] {word}")
                    print(f"  [{timestamp_str}] {word}")
                else:
                    word_entries.append(f"[??:??.??] {word}")
                    print(f"  [??:??.??] {word}")
            print(f"[Parakeet] === END WORD-LEVEL TRANSCRIPTION ===\n")

            # Format: each word on its own line with timestamp for the model
            transcription = "\n".join(word_entries)
            print(f"[Parakeet] Formatted {len(word_entries)} word-level entries for prompt")
        else:
            # Fallback: return full text without timestamps
            print("[Parakeet] No word timestamps available, returning full text")
            transcription = full_text

        print(f"[Parakeet] Transcription complete ({len(full_text)} chars)")
        return transcription

    except Exception as e:
        print(f"[Parakeet] Transcription error: {e}")
        import traceback
        traceback.print_exc()
        return ""


def unload_parakeet_model():
    """Unload Parakeet model to free memory"""
    global _parakeet_engine
    if _parakeet_engine is not None:
        try:
            _parakeet_engine.cpu()
        except Exception:
            pass
        del _parakeet_engine
        _parakeet_engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[Parakeet] Model unloaded")

# Settings file path (persistent across restarts - stored in mounted models dir)
SETTINGS_FILE = "/models/web_demo_settings.json"

# Default settings
DEFAULT_MODEL_SETTINGS = {
    "gpu_memory_utilization": 0.80,
    "max_model_len": 16384,
    "tensor_parallel_size": 1,
    "enforce_eager": False,
}

DEFAULT_GENERATION_SETTINGS = {
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 1.0,
    "top_k": -1,  # -1 means disabled
    "repetition_penalty": 1.0,
}

DEFAULT_VIDEO_SETTINGS = {
    "fps": 2.0,
    "max_frames": 128,
    "min_frames": 4,
}

DEFAULT_PROMPT_SETTING = {
    "prompt": "Explain what happens in this video with timestamps in bullet point format."
}


def load_settings():
    """Load settings from file, or return defaults if not found"""
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, 'r') as f:
                saved = json.load(f)
                print(f"[Settings] Loaded from {SETTINGS_FILE}")
                return saved
    except Exception as e:
        print(f"[Settings] Error loading settings: {e}")

    # Return defaults
    return {
        "model": DEFAULT_MODEL_SETTINGS.copy(),
        "generation": DEFAULT_GENERATION_SETTINGS.copy(),
        "video": DEFAULT_VIDEO_SETTINGS.copy(),
        "prompt": DEFAULT_PROMPT_SETTING.copy(),
    }


def save_settings(model_settings, generation_settings, video_settings, prompt_text):
    """Save all settings to file"""
    settings = {
        "model": model_settings,
        "generation": generation_settings,
        "video": video_settings,
        "prompt": {"prompt": prompt_text},
    }
    try:
        with open(SETTINGS_FILE, 'w') as f:
            json.dump(settings, f, indent=2)
        print(f"[Settings] Saved to {SETTINGS_FILE}")
        return "Settings saved!"
    except Exception as e:
        print(f"[Settings] Error saving settings: {e}")
        return f"Error saving settings: {e}"


# Load saved settings on startup
_saved_settings = load_settings()

# Current settings (will be updated by UI)
current_model_settings = _saved_settings.get("model", DEFAULT_MODEL_SETTINGS.copy())
current_generation_settings = _saved_settings.get("generation", DEFAULT_GENERATION_SETTINGS.copy())
current_video_settings = _saved_settings.get("video", DEFAULT_VIDEO_SETTINGS.copy())
current_prompt = _saved_settings.get("prompt", DEFAULT_PROMPT_SETTING.copy()).get("prompt", DEFAULT_PROMPT_SETTING["prompt"])


def unload_model():
    """Unload the current model and free GPU memory"""
    global model, processor, model_status

    if model is not None:
        try:
            destroy_model_parallel()
        except Exception:
            pass
        del model
        model = None

    if processor is not None:
        del processor
        processor = None

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    model_status = "Unloaded"


def get_gpu_info():
    """Get GPU information using nvidia-smi"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            gpus = []
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        gpus.append({
                            "index": int(parts[0]),
                            "name": parts[1],
                            "total_gb": float(parts[2]) / 1024,
                            "free_gb": float(parts[3]) / 1024
                        })
            return gpus
    except Exception:
        pass
    return []


def get_optimized_settings():
    """
    Calculate optimal vLLM parameters using KV cache math.

    Based on the model architecture, calculates the maximum context window
    that can fit in available VRAM after accounting for model weights,
    KV cache, and vision encoder overhead.

    KV Cache Formula:
    KV_cache_GB = 2 × num_layers × hidden_size × context_length × precision_bytes / (1024^3)
    """
    try:
        # Get GPU info
        gpus = get_gpu_info()
        if not gpus:
            return None, "Error: No GPU detected"

        gpu = gpus[0]  # Use first GPU
        total_vram_gb = gpu["total_gb"]
        available_vram_gb = gpu["free_gb"]
        gpu_name = gpu["name"]
        num_gpus = len(gpus)

        # Parse model info from MODEL_PATH
        # Qwen3-VL architecture parameters by size
        # Reference: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
        params_b = 4  # Default
        num_layers = 32
        hidden_size = 2560
        num_kv_heads = 4  # Qwen3-VL uses GQA (grouped query attention)
        head_dim = 128
        model_weights_gb = 8.0  # BF16 weights

        model_name = os.path.basename(MODEL_PATH)

        # Extract parameter count from model name
        size_match = re.search(r'(\d+)[Bb]', model_name)
        if size_match:
            params_b = int(size_match.group(1))

        # Qwen3-VL architecture specs by size
        # https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json
        if params_b <= 2:
            num_layers = 28
            hidden_size = 1536
            num_kv_heads = 2
            head_dim = 128
            model_weights_gb = 4.5  # BF16
        elif params_b <= 4:
            num_layers = 32
            hidden_size = 2560
            num_kv_heads = 4
            head_dim = 128
            model_weights_gb = 9.0  # BF16
        elif params_b <= 8:
            num_layers = 32
            hidden_size = 4096
            num_kv_heads = 8
            head_dim = 128
            model_weights_gb = 17.0  # BF16
        else:  # 32B+
            num_layers = 64
            hidden_size = 5120
            num_kv_heads = 8
            head_dim = 128
            model_weights_gb = 65.0  # BF16

        # Vision encoder overhead (ViT + projector) ~15-20% of model size
        vision_overhead_gb = model_weights_gb * 0.20

        # Safety buffer for activations, CUDA overhead, etc.
        safety_buffer_gb = 2.0

        # Available VRAM for KV cache
        context_vram_available_gb = available_vram_gb - model_weights_gb - vision_overhead_gb - safety_buffer_gb

        if context_vram_available_gb < 0.5:
            context_vram_available_gb = 0.5  # Minimum

        # KV Cache size calculation for Qwen3-VL
        # Qwen3-VL uses full attention (not GQA) for vision-language models
        # Empirically from vLLM: 128K context needs ~17.6GB for 4B model
        # This gives ~144KB per token, which matches: 2 * 32 layers * 2560 hidden * 2 bytes * ~1.1x overhead
        #
        # Formula: 2 (K+V) × num_layers × hidden_size × precision_bytes × overhead_factor
        precision_bytes = 2  # fp16/bf16 for KV cache
        overhead_factor = 1.1  # Account for vLLM internal overhead
        kv_cache_bytes_per_token = int(2 * num_layers * hidden_size * precision_bytes * overhead_factor)

        # Calculate max context tokens
        max_context_tokens = int((context_vram_available_gb * 1024**3) / kv_cache_bytes_per_token)

        # Cap at model's max supported context
        if max_context_tokens > 128000:
            max_context_tokens = 128000
        elif max_context_tokens < 2048:
            max_context_tokens = 2048

        # Round to nearest standard context window size
        common_sizes = [2048, 4096, 8192, 16384, 32768, 65536, 128000]
        recommended_context = 2048
        for size in common_sizes:
            if max_context_tokens >= size:
                recommended_context = size
            else:
                break

        # Calculate actual KV cache size for recommended context
        kv_cache_size_gb = (recommended_context * kv_cache_bytes_per_token) / (1024**3)

        # GPU memory utilization - vLLM applies this to TOTAL VRAM, not available
        # So we need to calculate what fraction of total VRAM we need
        total_required = model_weights_gb + vision_overhead_gb + kv_cache_size_gb + safety_buffer_gb

        # Calculate max safe utilization based on what's actually free
        # gpu_memory_utilization * total_vram must be <= available_vram
        max_safe_util = available_vram_gb / total_vram_gb

        # Target utilization: what we need / total, with 5% buffer
        target_util = (total_required / total_vram_gb) + 0.02

        # Use the minimum of what we need and what's available
        gpu_util = min(target_util, max_safe_util - 0.02)  # Leave 2% margin
        gpu_util = max(0.30, min(0.90, gpu_util))  # Clamp to 30-90%

        # Build reasoning explanation
        reasoning = f"GPU: {gpu_name}\n"
        reasoning += f"Total VRAM: {total_vram_gb:.1f}GB | Available: {available_vram_gb:.1f}GB\n\n"

        reasoning += f"Model: Qwen3-VL-{params_b}B\n"
        reasoning += f"  Weights: {model_weights_gb:.1f}GB (BF16)\n"
        reasoning += f"  Vision encoder: {vision_overhead_gb:.1f}GB\n"
        reasoning += f"  Architecture: {num_layers}L × {num_kv_heads}KV × {head_dim}d\n\n"

        reasoning += f"KV Cache Math:\n"
        reasoning += f"  Per token: {kv_cache_bytes_per_token:,} bytes\n"
        reasoning += f"  For {recommended_context:,} tokens: {kv_cache_size_gb:.2f}GB\n\n"

        reasoning += f"Memory Budget:\n"
        reasoning += f"  Model: {model_weights_gb:.1f}GB\n"
        reasoning += f"  Vision: {vision_overhead_gb:.1f}GB\n"
        reasoning += f"  KV cache: {kv_cache_size_gb:.2f}GB\n"
        reasoning += f"  Buffer: {safety_buffer_gb:.1f}GB\n"
        reasoning += f"  Total: {total_required:.1f}GB\n\n"

        reasoning += f"GPU Util Calc:\n"
        reasoning += f"  Max safe (available/total): {max_safe_util:.0%}\n"
        reasoning += f"  Target (required/total): {target_util:.0%}\n"
        reasoning += f"  Final: {gpu_util:.0%}\n\n"
        reasoning += f"Recommended: {recommended_context:,} context, {gpu_util:.0%} GPU util"

        if context_vram_available_gb < 2:
            reasoning += "\n\nWarning: Limited VRAM. Consider smaller model."

        return {
            "gpu_memory_utilization": round(gpu_util, 2),
            "max_model_len": recommended_context,
            "tensor_parallel_size": num_gpus,
            "enforce_eager": False,
        }, reasoning

    except Exception as e:
        return None, f"Error running optimizer: {str(e)}"


def optimize_settings_handler():
    """Handler for optimize button - returns optimized values for sliders"""
    settings, status = get_optimized_settings()

    if settings is None:
        # Return current values with error status
        return (
            DEFAULT_MODEL_SETTINGS["gpu_memory_utilization"],
            DEFAULT_MODEL_SETTINGS["max_model_len"],
            DEFAULT_MODEL_SETTINGS["tensor_parallel_size"],
            DEFAULT_MODEL_SETTINGS["enforce_eager"],
            status
        )

    return (
        settings["gpu_memory_utilization"],
        settings["max_model_len"],
        settings["tensor_parallel_size"],
        settings["enforce_eager"],
        status
    )


def load_model_with_settings(gpu_mem, max_len, tensor_parallel, enforce_eager):
    """Load the Qwen3-VL model with specified settings - generator for streaming status"""
    global model, processor, model_status, current_model_settings

    if not VLLM_AVAILABLE:
        model_status = "Error: vLLM not available"
        yield model_status
        return

    # Update current settings
    current_model_settings = {
        "gpu_memory_utilization": gpu_mem,
        "max_model_len": int(max_len),
        "tensor_parallel_size": int(tensor_parallel),
        "enforce_eager": enforce_eager,
    }

    # Unload existing model first
    model_status = "Unloading previous model..."
    yield model_status
    unload_model()
    time.sleep(1)

    model_status = "Initializing model load..."
    yield model_status

    try:
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

        model_status = f"Loading model from {MODEL_PATH}..."
        yield model_status

        model_status = f"Loading with settings: GPU mem={gpu_mem}, max_len={int(max_len)}, tensor_parallel={int(tensor_parallel)}, eager={enforce_eager}"
        yield model_status

        start_time = time.time()

        model = LLM(
            model=MODEL_PATH,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_mem,
            enforce_eager=enforce_eager,
            tensor_parallel_size=int(tensor_parallel),
            seed=0,
            max_model_len=int(max_len)
        )

        model_status = "Loading processor..."
        yield model_status

        processor = AutoProcessor.from_pretrained(MODEL_PATH)

        elapsed = time.time() - start_time
        model_status = f"Model loaded successfully in {elapsed:.1f}s"
        yield model_status

    except Exception as e:
        model_status = f"Error loading model: {str(e)}"
        model = None
        processor = None
        yield model_status


def reload_model_handler(gpu_mem, max_len, tensor_parallel, enforce_eager):
    """Handler for reload button - streams status updates"""
    for status in load_model_with_settings(gpu_mem, max_len, tensor_parallel, enforce_eager):
        yield status


def generate_summary(video_path, prompt_text, max_tokens, temperature, top_p, top_k, repetition_penalty,
                     fps, max_frames, min_frames, transcription: str = None):
    """Generate a summary for the selected video with current settings"""
    global model, processor, current_generation_settings, current_video_settings

    # Update current settings
    current_generation_settings = {
        "max_tokens": int(max_tokens),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": int(top_k),
        "repetition_penalty": repetition_penalty,
    }

    current_video_settings = {
        "fps": fps,
        "max_frames": int(max_frames),
        "min_frames": int(min_frames),
    }

    if not video_path or not os.path.exists(video_path):
        return f"Error: Video not found at {video_path}"

    if model is None:
        return "Error: Model not loaded. Please load the model first using the 'Reload Model' button."

    # Build the full prompt with transcription context
    if transcription:
        full_prompt = (
            f"The following is the word-by-word audio transcription of this video. "
            f"Each word has a timestamp [MM:SS.ms] showing exactly when it was spoken:\n\n"
            f"{transcription}\n\n"
            f"---\n\n"
            f"Use these timestamps to correlate what is being said with what you see happening "
            f"in the video at that exact moment. Include both the visual events AND the dialogue "
            f"in your description.\n\n"
            f"{prompt_text}"
        )
        print(f"[Qwen3-VL] Prompt includes transcription ({len(transcription)} chars)")
    else:
        full_prompt = prompt_text
        print("[Qwen3-VL] No transcription available - using prompt only")

    print(f"[Qwen3-VL] Full prompt:\n{full_prompt[:500]}...")

    # Build the message with video and prompt
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "fps": fps,
                    "max_frames": int(max_frames),
                    "min_frames": int(min_frames),
                },
                {"type": "text", "text": full_prompt}
            ]
        }
    ]

    try:
        # Prepare inputs for vLLM
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            image_patch_size=processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=True
        )

        mm_data = {}
        if image_inputs is not None:
            mm_data['image'] = image_inputs
        if video_inputs is not None:
            mm_data['video'] = video_inputs

        inputs = {
            'prompt': text,
            'multi_modal_data': mm_data,
            'mm_processor_kwargs': video_kwargs
        }

        # Build sampling params
        sampling_kwargs = {
            "max_tokens": int(max_tokens),
            "temperature": temperature,
        }

        if top_p < 1.0:
            sampling_kwargs["top_p"] = top_p
        if top_k > 0:
            sampling_kwargs["top_k"] = int(top_k)
        if repetition_penalty != 1.0:
            sampling_kwargs["repetition_penalty"] = repetition_penalty

        sampling_params = SamplingParams(**sampling_kwargs)
        outputs = model.generate(inputs, sampling_params=sampling_params)

        result = ""
        for output in outputs:
            for completion in output.outputs:
                result += completion.text

        return result

    except Exception as e:
        return f"Error generating summary: {str(e)}"


def on_generate_click(video_path, prompt_text, max_tokens, temperature, top_p, top_k, repetition_penalty,
                      fps, max_frames, min_frames,
                      gpu_mem, max_len, tensor_parallel, enforce_eager):
    """Handle generate button click - transcribes audio, loads model, generates, then unloads"""
    global model, processor, model_status

    if not video_path:
        yield "Error: No video selected", "Please select a video"
        return

    # Step 1: Transcribe video audio with Parakeet TDT
    yield "", "Transcribing audio with Parakeet TDT..."
    transcription = transcribe_video(video_path)
    if transcription:
        yield "", f"Transcription complete ({len(transcription.split(chr(10)))} segments)"
    else:
        yield "", "No speech detected or transcription failed - continuing without audio context"

    # Unload Parakeet to free VRAM for Qwen3-VL
    unload_parakeet_model()

    # Step 2: Load Qwen3-VL model if not loaded
    if model is None:
        for status in load_model_with_settings(gpu_mem, max_len, tensor_parallel, enforce_eager):
            yield "", status  # (summary, status)
            if "Error" in status:
                return

    # Step 3: Generate summary with transcription context
    yield "Generating summary...", "Model loaded - generating..."
    summary = generate_summary(video_path, prompt_text, max_tokens, temperature, top_p, top_k, repetition_penalty,
                               fps, max_frames, min_frames, transcription=transcription)

    # Step 4: Unload model to free VRAM
    yield summary, "Unloading model..."
    unload_model()
    model_status = "Unloaded (auto)"

    # Step 5: Return final state
    yield summary, model_status


def get_model_status():
    """Return current model status"""
    global model_status
    return model_status


def create_demo():
    """Create the Gradio interface"""

    with gr.Blocks(title="Video Summary - Qwen3-VL", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Video Summary Generator")

        with gr.Row():
            # Left side - Settings, Button and Summary output
            with gr.Column(scale=1):
                # Model Status indicator
                with gr.Group():
                    gr.Markdown("### Model Status")
                    model_status_display = gr.Textbox(
                        value=model_status,
                        label="Status",
                        interactive=False,
                        lines=2,
                    )

                # Settings Accordion
                with gr.Accordion("Settings", open=False):
                    # Model Loading Settings
                    with gr.Tab("Model Loading"):
                        gr.Markdown("*Changes require model reload*")
                        gpu_mem_slider = gr.Slider(
                            minimum=0.1,
                            maximum=0.95,
                            value=current_model_settings.get("gpu_memory_utilization", 0.80),
                            step=0.05,
                            label="GPU Memory Utilization",
                            info="Fraction of GPU memory to use (0.1-0.95)"
                        )
                        max_model_len_slider = gr.Slider(
                            minimum=1024,
                            maximum=131072,
                            value=current_model_settings.get("max_model_len", 16384),
                            step=1024,
                            label="Max Model Length (Context)",
                            info="Maximum sequence length"
                        )
                        tensor_parallel_slider = gr.Slider(
                            minimum=1,
                            maximum=8,
                            value=current_model_settings.get("tensor_parallel_size", 1),
                            step=1,
                            label="Tensor Parallel Size",
                            info="Number of GPUs to use"
                        )
                        enforce_eager_checkbox = gr.Checkbox(
                            value=current_model_settings.get("enforce_eager", False),
                            label="Enforce Eager Mode",
                            info="Disable CUDA graphs (useful for debugging)"
                        )
                        with gr.Row():
                            optimize_btn = gr.Button("Optimize", variant="secondary")
                            reload_model_btn = gr.Button("Reload Model", variant="primary")

                    # Generation Settings
                    with gr.Tab("Generation"):
                        max_tokens_slider = gr.Slider(
                            minimum=64,
                            maximum=8192,
                            value=current_generation_settings.get("max_tokens", 2048),
                            step=64,
                            label="Max Tokens",
                            info="Maximum output tokens"
                        )
                        temperature_slider = gr.Slider(
                            minimum=0.0,
                            maximum=2.0,
                            value=current_generation_settings.get("temperature", 0.7),
                            step=0.05,
                            label="Temperature",
                            info="Randomness (0=deterministic, higher=more random)"
                        )
                        top_p_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=current_generation_settings.get("top_p", 1.0),
                            step=0.05,
                            label="Top P (Nucleus Sampling)",
                            info="Cumulative probability threshold (1.0=disabled)"
                        )
                        top_k_slider = gr.Slider(
                            minimum=-1,
                            maximum=100,
                            value=current_generation_settings.get("top_k", -1),
                            step=1,
                            label="Top K",
                            info="Number of top tokens to consider (-1=disabled)"
                        )
                        repetition_penalty_slider = gr.Slider(
                            minimum=1.0,
                            maximum=2.0,
                            value=current_generation_settings.get("repetition_penalty", 1.0),
                            step=0.05,
                            label="Repetition Penalty",
                            info="Penalty for repeated text (1.0=no penalty)"
                        )

                    # Video Processing Settings
                    with gr.Tab("Video Processing"):
                        # Preset selector for quick configuration
                        processing_preset = gr.Radio(
                            choices=["Quick", "Normal", "Longer"],
                            value="Normal",
                            label="Processing Preset",
                            info="Quick: fewer frames, fast. Normal: balanced. Longer: more frames for longer videos."
                        )
                        fps_slider = gr.Slider(
                            minimum=0.5,
                            maximum=30.0,
                            value=current_video_settings.get("fps", 2.0),
                            step=0.5,
                            label="FPS (Frames Per Second)",
                            info="Frame sampling rate"
                        )
                        max_frames_slider = gr.Slider(
                            minimum=4,
                            maximum=512,
                            value=current_video_settings.get("max_frames", 128),
                            step=4,
                            label="Max Frames",
                            info="Maximum number of frames to extract"
                        )
                        min_frames_slider = gr.Slider(
                            minimum=1,
                            maximum=32,
                            value=current_video_settings.get("min_frames", 4),
                            step=1,
                            label="Min Frames",
                            info="Minimum number of frames to extract"
                        )

                        # Preset change handler
                        def apply_preset(preset):
                            if preset == "Quick":
                                return 1.0, 32, 4  # Low FPS, fewer frames
                            elif preset == "Longer":
                                return 1.0, 256, 8  # Low FPS, many more frames for longer videos
                            else:  # Normal
                                return 2.0, 128, 4  # Default balanced settings

                        processing_preset.change(
                            fn=apply_preset,
                            inputs=[processing_preset],
                            outputs=[fps_slider, max_frames_slider, min_frames_slider]
                        )

                    # Save Settings Button
                    save_settings_btn = gr.Button("Save Settings", variant="secondary")
                    save_status = gr.Textbox(label="", interactive=False, visible=False)

                # Prompt input
                prompt_input = gr.Textbox(
                    value=current_prompt,
                    label="Prompt",
                    placeholder="Enter your prompt here...",
                    lines=3
                )

                generate_btn = gr.Button("Generate Summary", variant="primary", size="lg")

                summary_output = gr.Textbox(
                    label="Summary",
                    placeholder="Click 'Generate Summary' to analyze the video...",
                    lines=20,
                    max_lines=40
                )

            # Right side - Video selector and player
            with gr.Column(scale=1):
                available_videos = get_available_videos()
                video_selector = gr.Dropdown(
                    choices=available_videos,
                    value=available_videos[0] if available_videos else None,
                    label="Select Video",
                    info="Choose a video file to analyze"
                )
                video_player = gr.Video(
                    value=available_videos[0] if available_videos else None,
                    label="Video Preview",
                    interactive=False,
                    height=500
                )

                # Update video player when selection changes
                video_selector.change(
                    fn=lambda x: x,
                    inputs=[video_selector],
                    outputs=[video_player]
                )

        # Connect optimize button - updates sliders with optimized values
        optimize_btn.click(
            fn=optimize_settings_handler,
            inputs=[],
            outputs=[
                gpu_mem_slider,
                max_model_len_slider,
                tensor_parallel_slider,
                enforce_eager_checkbox,
                model_status_display
            ]
        )

        # Connect reload model button
        reload_model_btn.click(
            fn=reload_model_handler,
            inputs=[gpu_mem_slider, max_model_len_slider, tensor_parallel_slider, enforce_eager_checkbox],
            outputs=[model_status_display]
        )

        # Connect generate button - includes model settings for auto-load
        # Outputs to both summary and status display
        generate_btn.click(
            fn=on_generate_click,
            inputs=[
                video_selector,
                prompt_input,
                max_tokens_slider, temperature_slider, top_p_slider, top_k_slider, repetition_penalty_slider,
                fps_slider, max_frames_slider, min_frames_slider,
                gpu_mem_slider, max_model_len_slider, tensor_parallel_slider, enforce_eager_checkbox
            ],
            outputs=[summary_output, model_status_display]
        )

        # Save settings handler
        def save_settings_handler(gpu_mem, max_len, tensor_parallel, enforce_eager,
                                   max_tokens, temperature, top_p, top_k, rep_penalty,
                                   fps, max_frames, min_frames, prompt):
            model_settings = {
                "gpu_memory_utilization": gpu_mem,
                "max_model_len": int(max_len),
                "tensor_parallel_size": int(tensor_parallel),
                "enforce_eager": enforce_eager,
            }
            generation_settings = {
                "max_tokens": int(max_tokens),
                "temperature": temperature,
                "top_p": top_p,
                "top_k": int(top_k),
                "repetition_penalty": rep_penalty,
            }
            video_settings = {
                "fps": fps,
                "max_frames": int(max_frames),
                "min_frames": int(min_frames),
            }
            result = save_settings(model_settings, generation_settings, video_settings, prompt)
            return gr.update(value=result, visible=True)

        save_settings_btn.click(
            fn=save_settings_handler,
            inputs=[
                gpu_mem_slider, max_model_len_slider, tensor_parallel_slider, enforce_eager_checkbox,
                max_tokens_slider, temperature_slider, top_p_slider, top_k_slider, repetition_penalty_slider,
                fps_slider, max_frames_slider, min_frames_slider,
                prompt_input
            ],
            outputs=[save_status]
        )

    return demo


if __name__ == "__main__":
    print("Starting Qwen3-VL Video Summary Demo...")
    print(f"Model path: {MODEL_PATH}")
    print("Transcription: Parakeet TDT (nvidia/parakeet-tdt-0.6b-v3)")
    print(f"Videos directory: {VIDEOS_DIR}")

    available = get_available_videos()
    if available:
        print(f"Found {len(available)} video(s):")
        for v in available:
            print(f"  - {os.path.basename(v)}")
    else:
        print(f"Warning: No videos found in {VIDEOS_DIR}")
        print("Make sure to mount your video files")

    demo = create_demo()
    demo.queue().launch(
        server_port=8001,
        server_name="0.0.0.0",
        share=False,
        allowed_paths=[VIDEOS_DIR]
    )
