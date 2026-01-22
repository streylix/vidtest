"""
Resource Profiler for Qwen3-VL Model Selection

Analyzes GPU VRAM and system RAM to recommend optimal Qwen3-VL model size.

VRAM estimates based on:
- Model weights: parameters × 2 bytes (BF16/FP16)
- KV cache overhead for context
- Vision encoder overhead (~20% additional for video processing)
- Activation memory

References:
- https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-VL.html
- https://www.hardware-corner.net/guides/qwen3-hardware-requirements/
- https://github.com/QwenLM/Qwen3-VL
"""

import subprocess
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPUInfo:
    name: str
    vram_total_gb: float
    vram_free_gb: float
    index: int


@dataclass
class SystemResources:
    gpus: list[GPUInfo]
    ram_total_gb: float
    ram_available_gb: float
    total_vram_gb: float
    total_free_vram_gb: float


@dataclass
class QwenModelConfig:
    name: str
    param_size: str
    hf_repo: str
    min_vram_gb: float
    recommended_vram_gb: float
    max_context_length: int
    description: str


# Qwen3-VL model configurations
# VRAM estimates: weights (params × 2 bytes for BF16) + ~30% overhead for KV cache, activations, vision encoder
# 2B: ~4GB weights + overhead = ~6GB min, ~8GB comfortable
# 4B: ~8GB weights + overhead = ~10GB min, ~12GB comfortable
# 8B: ~16GB weights + overhead = ~18GB min, ~24GB comfortable
# 32B: ~64GB weights + overhead = ~70GB min, ~80GB comfortable
QWEN_MODELS = [
    QwenModelConfig(
        name="Qwen3-VL-2B-Instruct",
        param_size="2B",
        hf_repo="Qwen/Qwen3-VL-2B-Instruct",
        min_vram_gb=6.0,
        recommended_vram_gb=8.0,
        max_context_length=128000,  # Default context, can use up to 262K
        description="Smallest model, fastest inference, good for simple tasks"
    ),
    QwenModelConfig(
        name="Qwen3-VL-4B-Instruct",
        param_size="4B",
        hf_repo="Qwen/Qwen3-VL-4B-Instruct",
        min_vram_gb=10.0,
        recommended_vram_gb=12.0,
        max_context_length=128000,
        description="Balanced performance and quality"
    ),
    QwenModelConfig(
        name="Qwen3-VL-8B-Instruct",
        param_size="8B",
        hf_repo="Qwen/Qwen3-VL-8B-Instruct",
        min_vram_gb=18.0,
        recommended_vram_gb=24.0,
        max_context_length=128000,
        description="Higher quality, requires more VRAM"
    ),
    QwenModelConfig(
        name="Qwen3-VL-32B-Instruct",
        param_size="32B",
        hf_repo="Qwen/Qwen3-VL-32B-Instruct",
        min_vram_gb=70.0,
        recommended_vram_gb=80.0,
        max_context_length=128000,
        description="Highest quality, requires high-end GPU(s)"
    ),
]


def get_gpu_info() -> list[GPUInfo]:
    """Get GPU information using nvidia-smi."""
    gpus = []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        gpus.append(GPUInfo(
                            index=int(parts[0]),
                            name=parts[1],
                            vram_total_gb=float(parts[2]) / 1024,
                            vram_free_gb=float(parts[3]) / 1024
                        ))
    except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
        pass
    return gpus


def get_system_ram() -> tuple[float, float]:
    """Get system RAM info in GB. Returns (total, available)."""
    try:
        with open("/proc/meminfo", "r") as f:
            meminfo = f.read()

        total_match = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
        avail_match = re.search(r"MemAvailable:\s+(\d+)\s+kB", meminfo)

        total_gb = float(total_match.group(1)) / (1024 * 1024) if total_match else 0
        avail_gb = float(avail_match.group(1)) / (1024 * 1024) if avail_match else 0

        return total_gb, avail_gb
    except Exception:
        return 0.0, 0.0


def get_system_resources() -> SystemResources:
    """Gather all system resource information."""
    gpus = get_gpu_info()
    ram_total, ram_available = get_system_ram()

    total_vram = sum(gpu.vram_total_gb for gpu in gpus)
    total_free_vram = sum(gpu.vram_free_gb for gpu in gpus)

    return SystemResources(
        gpus=gpus,
        ram_total_gb=ram_total,
        ram_available_gb=ram_available,
        total_vram_gb=total_vram,
        total_free_vram_gb=total_free_vram
    )


def calculate_optimal_config(resources: SystemResources) -> dict:
    """
    Calculate optimal Qwen3-VL configuration based on available resources.

    Uses vLLM optimization guidelines from:
    https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-VL.html
    https://docs.vllm.ai/en/stable/configuration/optimization/

    Returns dict with:
    - recommended_model: QwenModelConfig
    - all_viable_models: list of viable QwenModelConfig
    - suggested_gpu_memory_utilization: float (0.0-1.0)
    - suggested_max_model_len: int
    - suggested_limit_mm_per_prompt: dict
    - reasoning: str
    """
    available_vram = resources.total_free_vram_gb
    num_gpus = len(resources.gpus)

    # Reserve ~15% VRAM for video processing overhead (frames, tensors, vision encoder)
    usable_vram = available_vram * 0.85

    # Find viable models (can run at minimum)
    viable_models = [m for m in QWEN_MODELS if m.min_vram_gb <= usable_vram]

    # Find recommended model (comfortable headroom)
    recommended = None
    for model in reversed(QWEN_MODELS):  # Start from largest
        if model.recommended_vram_gb <= usable_vram:
            recommended = model
            break

    # Fallback to smallest viable if no recommended fits
    if recommended is None and viable_models:
        recommended = viable_models[0]

    # Calculate vLLM parameters based on headroom
    # Reference: https://docs.vllm.ai/en/stable/configuration/optimization/
    if recommended:
        headroom_ratio = usable_vram / recommended.recommended_vram_gb

        # gpu_memory_utilization: vLLM default is 0.9
        # Higher values increase throughput but risk OOM
        # For video processing, be more conservative due to vision encoder overhead
        if headroom_ratio >= 1.5:
            gpu_util = 0.90  # Plenty of headroom, can be aggressive
        elif headroom_ratio >= 1.2:
            gpu_util = 0.85  # Good headroom
        elif headroom_ratio >= 1.0:
            gpu_util = 0.80  # Recommended VRAM available
        else:
            gpu_util = 0.70  # Tight on memory, be conservative

        # max_model_len: Qwen3-VL supports up to 262K context
        # Default recommendation from vLLM docs: 128000 for most scenarios
        # Reduce for tighter memory situations
        if headroom_ratio >= 1.5:
            max_len = 128000  # Full recommended context
        elif headroom_ratio >= 1.2:
            max_len = 65536   # Good for most video tasks
        elif headroom_ratio >= 1.0:
            max_len = 32768   # Moderate context
        elif headroom_ratio >= 0.8:
            max_len = 16384   # Conservative
        else:
            max_len = 8192    # Minimum viable for video

        # limit_mm_per_prompt: Controls multimodal memory usage
        # Reference: https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-VL.html
        if headroom_ratio >= 1.3:
            mm_limits = {"image": 10, "video": 2}
        elif headroom_ratio >= 1.0:
            mm_limits = {"image": 5, "video": 1}
        else:
            mm_limits = {"image": 3, "video": 1}
    else:
        gpu_util = 0.70
        max_len = 4096
        mm_limits = {"image": 2, "video": 1}

    # Build reasoning
    reasoning_parts = [
        f"Detected {num_gpus} GPU(s) with {available_vram:.1f}GB free VRAM",
        f"Usable VRAM (after 15% video overhead): {usable_vram:.1f}GB",
    ]

    if recommended:
        reasoning_parts.append(
            f"Recommended: {recommended.name} (needs {recommended.recommended_vram_gb}GB, min {recommended.min_vram_gb}GB)"
        )
        if headroom_ratio < 1.0:
            reasoning_parts.append(
                f"WARNING: Running at minimum specs. Consider reducing max_model_len if OOM occurs."
            )
    else:
        reasoning_parts.append("WARNING: Insufficient VRAM for any Qwen3-VL model")

    return {
        "recommended_model": recommended,
        "all_viable_models": viable_models,
        "suggested_gpu_memory_utilization": gpu_util,
        "suggested_max_model_len": max_len,
        "suggested_limit_mm_per_prompt": mm_limits,
        "suggested_tensor_parallel_size": num_gpus if num_gpus > 0 else 1,
        "reasoning": "\n".join(reasoning_parts),
        "resources": resources
    }


def print_recommendation(config: dict) -> None:
    """Print formatted recommendation to console."""
    resources = config["resources"]

    print("\n" + "=" * 60)
    print("SYSTEM RESOURCE ANALYSIS")
    print("=" * 60)

    # GPU Info
    print("\nGPU(s) Detected:")
    if resources.gpus:
        for gpu in resources.gpus:
            print(f"  [{gpu.index}] {gpu.name}")
            print(f"      VRAM: {gpu.vram_free_gb:.1f}GB free / {gpu.vram_total_gb:.1f}GB total")
        print(f"\n  Total VRAM: {resources.total_free_vram_gb:.1f}GB free / {resources.total_vram_gb:.1f}GB total")
    else:
        print("  No NVIDIA GPUs detected!")

    # RAM Info
    print(f"\nSystem RAM: {resources.ram_available_gb:.1f}GB available / {resources.ram_total_gb:.1f}GB total")

    print("\n" + "-" * 60)
    print("QWEN3-VL MODEL RECOMMENDATION")
    print("-" * 60)

    print(f"\n{config['reasoning']}")

    if config["recommended_model"]:
        model = config["recommended_model"]
        mm_limits = config["suggested_limit_mm_per_prompt"]

        print(f"\n>>> RECOMMENDED: {model.name} <<<")
        print(f"    {model.description}")
        print(f"\n    Suggested vLLM settings:")
        print(f"      gpu_memory_utilization: {config['suggested_gpu_memory_utilization']}")
        print(f"      max_model_len: {config['suggested_max_model_len']}")
        print(f"      tensor_parallel_size: {config['suggested_tensor_parallel_size']}")
        print(f"      limit_mm_per_prompt: image={mm_limits['image']}, video={mm_limits['video']}")

        print(f"\n    Example vLLM initialization:")
        print(f"      LLM(")
        print(f"          model=\"{model.hf_repo}\",")
        print(f"          gpu_memory_utilization={config['suggested_gpu_memory_utilization']},")
        print(f"          max_model_len={config['suggested_max_model_len']},")
        print(f"          tensor_parallel_size={config['suggested_tensor_parallel_size']},")
        print(f"          limit_mm_per_prompt={{\"image\": {mm_limits['image']}, \"video\": {mm_limits['video']}}},")
        print(f"          trust_remote_code=True,")
        print(f"      )")

    print("\n" + "-" * 60)
    print("ALL AVAILABLE MODELS")
    print("-" * 60)

    for model in QWEN_MODELS:
        viable = model in config["all_viable_models"]
        recommended = model == config["recommended_model"]

        status = ""
        if recommended:
            status = " [RECOMMENDED]"
        elif viable:
            status = " [VIABLE]"
        else:
            status = " [INSUFFICIENT VRAM]"

        print(f"\n  {model.param_size}: {model.name}{status}")
        print(f"      Min VRAM: {model.min_vram_gb}GB | Recommended: {model.recommended_vram_gb}GB")
        print(f"      HuggingFace: {model.hf_repo}")

    print("\n" + "=" * 60)


def get_model_by_size(size: str) -> Optional[QwenModelConfig]:
    """Get model config by size string (e.g., '2B', '4B', '8B', '32B')."""
    size = size.upper().replace("B", "") + "B"
    for model in QWEN_MODELS:
        if model.param_size == size:
            return model
    return None


def export_config_json(config: dict) -> dict:
    """Export configuration as a JSON-serializable dict."""
    model = config.get("recommended_model")
    return {
        "model": {
            "name": model.name if model else None,
            "hf_repo": model.hf_repo if model else None,
            "param_size": model.param_size if model else None,
        },
        "vllm_settings": {
            "gpu_memory_utilization": config["suggested_gpu_memory_utilization"],
            "max_model_len": config["suggested_max_model_len"],
            "tensor_parallel_size": config["suggested_tensor_parallel_size"],
            "limit_mm_per_prompt": config["suggested_limit_mm_per_prompt"],
            "trust_remote_code": True,
            "enforce_eager": False,
        },
        "resources": {
            "gpu_count": len(config["resources"].gpus),
            "total_vram_gb": config["resources"].total_vram_gb,
            "free_vram_gb": config["resources"].total_free_vram_gb,
            "ram_total_gb": config["resources"].ram_total_gb,
            "ram_available_gb": config["resources"].ram_available_gb,
        },
        "viable_models": [m.param_size for m in config["all_viable_models"]],
    }


if __name__ == "__main__":
    import sys
    import json

    resources = get_system_resources()
    config = calculate_optimal_config(resources)

    # Check for --json flag
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        print(json.dumps(export_config_json(config), indent=2))
    else:
        print_recommendation(config)
