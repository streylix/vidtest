#!/bin/bash
#
# Video-to-Text Pipeline Model Setup
# Downloads Parakeet TDT, BEATs, and Qwen3-VL models
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}/models"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_header() {
    echo ""
    echo -e "${BLUE}============================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}============================================================${NC}"
}

print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check dependencies
check_dependencies() {
    print_header "Checking Dependencies"

    local missing=()

    if ! command -v python3 &> /dev/null; then
        missing+=("python3")
    fi

    if ! command -v pip &> /dev/null && ! command -v pip3 &> /dev/null; then
        missing+=("pip")
    fi

    if ! command -v git &> /dev/null; then
        missing+=("git")
    fi

    if [ ${#missing[@]} -ne 0 ]; then
        print_error "Missing dependencies: ${missing[*]}"
        echo "Please install them and run this script again."
        exit 1
    fi

    # Check for huggingface_hub
    if ! python3 -c "import huggingface_hub" 2>/dev/null; then
        print_info "Installing huggingface_hub..."
        pip3 install --quiet huggingface_hub
    fi

    print_info "All dependencies satisfied"
}

# Create models directory
setup_directories() {
    print_header "Setting Up Directories"

    mkdir -p "${MODELS_DIR}"
    mkdir -p "${MODELS_DIR}/.cache"
    mkdir -p "${MODELS_DIR}/huggingface"
    mkdir -p "${MODELS_DIR}/beats"

    print_info "Models directory: ${MODELS_DIR}"
}

# Download Parakeet TDT model
download_parakeet() {
    print_header "Downloading Parakeet TDT Model"

    local parakeet_dir="${MODELS_DIR}/huggingface/hub/models--nvidia--parakeet-tdt-0.6b-v3"

    if [ -d "${parakeet_dir}" ] && [ -f "${parakeet_dir}/snapshots/"*"/model_weights.ckpt" ] 2>/dev/null; then
        print_info "Parakeet TDT model already exists, skipping..."
        return 0
    fi

    print_info "Downloading NVIDIA Parakeet TDT 0.6B v3..."
    print_info "Model size: ~1.2GB"

    # Download using huggingface-cli
    HF_HOME="${MODELS_DIR}/huggingface" python3 << 'EOF'
from huggingface_hub import snapshot_download
import os

hf_home = os.environ.get('HF_HOME', 'models/huggingface')
os.environ['HF_HOME'] = hf_home

print(f"Using HuggingFace cache: {hf_home}")
print("Downloading nvidia/parakeet-tdt-0.6b-v3...")

snapshot_download(
    repo_id="nvidia/parakeet-tdt-0.6b-v3",
    resume_download=True
)

print("Download complete!")
EOF

    print_info "Parakeet TDT model downloaded successfully"
}

# Download BEATs model
download_beats() {
    print_header "Downloading BEATs Model"

    local beats_dir="${MODELS_DIR}/beats"

    if [ -f "${beats_dir}/BEATs_iter3_plus_AS2M.pt" ]; then
        print_info "BEATs model already exists, skipping..."
        return 0
    fi

    print_info "Downloading BEATs model (AS2M fine-tuned)..."

    # BEATs model from Microsoft
    python3 << 'EOF'
import os
import urllib.request
import sys

beats_dir = os.environ.get('BEATS_DIR', 'models/beats')
# BEATs iter3+ AS2M model - best performing variant
model_url = "https://valle.blob.core.windows.net/share/BEATs/BEATs_iter3_plus_AS2M.pt?sv=2020-08-04&st=2023-03-01T07%3A51%3A05Z&se=2033-03-02T07%3A51%3A00Z&sr=c&sp=rl&sig=QJXmSJG9DbMKf48UDIU1MfzIro8HQOf3sqlNXiflY1I%3D"
model_path = os.path.join(beats_dir, "BEATs_iter3_plus_AS2M.pt")

print(f"Downloading to {model_path}...")

def progress_hook(count, block_size, total_size):
    if total_size > 0:
        percent = int(count * block_size * 100 / total_size)
        sys.stdout.write(f"\r  Progress: {percent}%")
        sys.stdout.flush()

urllib.request.urlretrieve(model_url, model_path, progress_hook)
print("\n  Download complete!")
EOF

    export BEATS_DIR="${beats_dir}"

    print_info "BEATs model downloaded successfully"
}

# Run resource profiler and get Qwen recommendation
run_profiler() {
    print_header "Analyzing System Resources"

    # Run the profiler
    python3 "${SCRIPT_DIR}/app/vidtotext/resource_profiler.py"
}

# Get user's Qwen model choice
select_qwen_model() {
    print_header "Select Qwen3-VL Model"

    echo ""
    echo "Available Qwen3-VL models (VRAM requirements for BF16 inference):"
    echo ""
    echo "  1) Qwen3-VL-2B-Instruct  (Min: 6GB, Recommended: 8GB VRAM)   - Fastest, basic quality"
    echo "  2) Qwen3-VL-4B-Instruct  (Min: 10GB, Recommended: 12GB VRAM) - Balanced"
    echo "  3) Qwen3-VL-8B-Instruct  (Min: 18GB, Recommended: 24GB VRAM) - Higher quality"
    echo "  4) Qwen3-VL-32B-Instruct (Min: 70GB, Recommended: 80GB VRAM) - Highest quality"
    echo "  5) Skip Qwen3-VL download"
    echo ""
    echo "Note: VRAM includes model weights + KV cache + vision encoder overhead"
    echo ""

    while true; do
        read -p "Enter your choice [1-5]: " choice
        case $choice in
            1) QWEN_MODEL="Qwen/Qwen3-VL-2B-Instruct"; QWEN_NAME="Qwen3-VL-2B-Instruct"; break;;
            2) QWEN_MODEL="Qwen/Qwen3-VL-4B-Instruct"; QWEN_NAME="Qwen3-VL-4B-Instruct"; break;;
            3) QWEN_MODEL="Qwen/Qwen3-VL-8B-Instruct"; QWEN_NAME="Qwen3-VL-8B-Instruct"; break;;
            4) QWEN_MODEL="Qwen/Qwen3-VL-32B-Instruct"; QWEN_NAME="Qwen3-VL-32B-Instruct"; break;;
            5) QWEN_MODEL=""; break;;
            *) echo "Invalid choice. Please enter 1-5.";;
        esac
    done
}

# Download Qwen3-VL model
download_qwen() {
    if [ -z "${QWEN_MODEL}" ]; then
        print_info "Skipping Qwen3-VL download"
        return 0
    fi

    print_header "Downloading Qwen3-VL Model"

    local qwen_dir="${MODELS_DIR}/${QWEN_NAME}"

    if [ -d "${qwen_dir}" ] && [ -f "${qwen_dir}/config.json" ]; then
        print_info "Qwen3-VL model already exists at ${qwen_dir}"
        read -p "Re-download? [y/N]: " redownload
        if [[ ! "${redownload}" =~ ^[Yy]$ ]]; then
            return 0
        fi
    fi

    print_info "Downloading ${QWEN_MODEL}..."
    print_info "This may take a while depending on your internet connection..."
    echo ""

    # Use huggingface-cli to download
    python3 << EOF
from huggingface_hub import snapshot_download
import os

model_id = "${QWEN_MODEL}"
local_dir = "${qwen_dir}"

print(f"Downloading {model_id} to {local_dir}...")

snapshot_download(
    repo_id=model_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True
)

print("Download complete!")
EOF

    print_info "Qwen3-VL model downloaded successfully"
}

# Save vLLM config based on profiler recommendation
save_vllm_config() {
    print_header "Saving Optimized vLLM Configuration"

    local config_file="${MODELS_DIR}/vllm_config.json"

    # Generate and save config
    python3 "${SCRIPT_DIR}/app/vidtotext/resource_profiler.py" --json > "${config_file}"

    if [ -f "${config_file}" ]; then
        print_info "Saved optimized vLLM config to ${config_file}"
        echo ""
        echo "Configuration:"
        cat "${config_file}"
    fi
}

# Update docker-compose with selected model
update_docker_compose() {
    if [ -z "${QWEN_MODEL}" ]; then
        return 0
    fi

    print_header "Updating Configuration"

    local compose_file="${SCRIPT_DIR}/docker-compose.yaml"

    if [ -f "${compose_file}" ]; then
        # Update MODEL_PATH in docker-compose.yaml
        sed -i "s|MODEL_PATH: /models/Qwen3-VL-[^[:space:]]*|MODEL_PATH: /models/${QWEN_NAME}|g" "${compose_file}"
        print_info "Updated docker-compose.yaml with MODEL_PATH: /models/${QWEN_NAME}"
    fi
}

# Print summary
print_summary() {
    print_header "Setup Complete"

    echo ""
    echo "Models installed in: ${MODELS_DIR}"
    echo ""
    echo "Installed models:"

    if [ -d "${MODELS_DIR}/huggingface/hub/models--nvidia--parakeet-tdt-0.6b-v3" ]; then
        echo -e "  ${GREEN}✓${NC} Parakeet TDT 0.6B v3 (NVIDIA)"
    fi

    if [ -f "${MODELS_DIR}/beats/BEATs_iter3_plus_AS2M.pt" ]; then
        echo -e "  ${GREEN}✓${NC} BEATs (AS2M)"
    fi

    if [ -n "${QWEN_MODEL}" ] && [ -d "${MODELS_DIR}/${QWEN_NAME}" ]; then
        echo -e "  ${GREEN}✓${NC} ${QWEN_NAME}"
    fi

    if [ -f "${MODELS_DIR}/vllm_config.json" ]; then
        echo -e "  ${GREEN}✓${NC} vLLM config (models/vllm_config.json)"
    fi

    echo ""
    echo "Next steps:"
    echo "  1. Rebuild Docker containers: docker compose build --no-cache"
    echo "  2. Start services: docker compose up -d"
    echo "  3. Check logs: docker compose logs -f web"
    echo ""
    echo "The vLLM config file contains optimized settings for your hardware."
    echo "Use these settings when initializing the Qwen3-VL model in your code."
    echo ""
}

# Main
main() {
    print_header "Video-to-Text Pipeline Model Setup"

    check_dependencies
    setup_directories
    download_parakeet
    download_beats
    run_profiler
    select_qwen_model
    download_qwen
    update_docker_compose
    save_vllm_config
    print_summary
}

# Run main
main "$@"
