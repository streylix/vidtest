"""
Parakeet TDT transcription engine for video-to-text pipeline.

GPU-FIRST ARCHITECTURE:
- Requires CUDA GPU (no CPU fallback)
- Explicit GPU device assignment and memory management
- Singleton pattern to avoid loading multiple models

Model: nvidia/parakeet-tdt-0.6b-v3

Usage:
    from vidtotext.transcription_engine import transcribe, get_engine

    # High-level API (recommended)
    text, transcript_data, timestamped_segments = transcribe(
        audio_file="path/to/audio.mp3",
        chunk_duration=300  # 5 minutes
    )

    # Low-level API
    engine = get_engine()
    engine.load_model()
    text, transcript_data, timestamped_segments = engine.transcribe(audio_file)
    engine.unload_model()
"""

import os
import logging
import torch
from abc import ABC, abstractmethod
from typing import Tuple, List, Dict, Optional

logger = logging.getLogger(__name__)

# =============================================================================
# GPU VERIFICATION (GPU-FIRST POLICY)
# =============================================================================

if not torch.cuda.is_available():
    raise RuntimeError("GPU required. Ensure NVIDIA GPU with CUDA is available.")

DEVICE = torch.device("cuda")
logger.info(f"Transcription Engine GPU: {torch.cuda.get_device_name(0)}")


# =============================================================================
# ABSTRACT BASE CLASS
# =============================================================================

class TranscriptionEngine(ABC):
    """
    Abstract base class for transcription engines.

    All engines must implement:
    - load_model(): Load model onto GPU
    - unload_model(): Free GPU memory
    - transcribe(): Process audio and return standardized format
    """

    def __init__(self, **kwargs):
        self.model = None
        self.device = DEVICE
        self.kwargs = kwargs

    @abstractmethod
    def load_model(self):
        """Load transcription model onto GPU."""
        pass

    @abstractmethod
    def unload_model(self):
        """Unload model and free GPU memory."""
        pass

    @abstractmethod
    def transcribe(self, audio_file: str, **kwargs) -> Tuple[str, Dict, List[Dict]]:
        """
        Transcribe audio file.

        Args:
            audio_file: Path to audio/video file
            **kwargs: Engine-specific options

        Returns:
            Tuple of (text, transcript_data, timestamped_segments)
            - text: Full transcript as string
            - transcript_data: Dict with 'segments' (list of segment dicts) and 'language'
            - timestamped_segments: List of dicts with 'text', 'start', 'end', 'timestamp'
        """
        pass


# =============================================================================
# PARAKEET ENGINE
# =============================================================================

class ParakeetEngine(TranscriptionEngine):
    """
    NVIDIA Parakeet TDT 0.6B v3 transcription engine.

    Parakeet handles long audio with chunking to avoid GPU OOM errors.
    Provides word-level timestamps out of the box.

    Model: nvidia/parakeet-tdt-0.6b-v3
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_name = "nvidia/parakeet-tdt-0.6b-v3"

    def load_model(self):
        """Load Parakeet model onto GPU."""
        if self.model is not None:
            logger.info("Parakeet model already loaded")
            return

        # Disable PyTorch JIT to prevent segfault with NeMo
        # This must be done before importing nemo.collections.asr
        os.environ['PYTORCH_JIT'] = '0'
        torch.jit._state.disable()

        # Disable CUDA graphs globally for thread-safe concurrent processing
        # NeMo checks this environment variable
        os.environ['NEMO_DISABLE_CUDA_GRAPH'] = '1'

        # Lazy import (after JIT disabled)
        import nemo.collections.asr as nemo_asr

        logger.info(f"Loading Parakeet model: {self.model_name}")

        # Models must be in external models directory
        external_hf_dir = "/models/huggingface"
        model_cache_dir = os.path.join(external_hf_dir, "hub", "models--nvidia--parakeet-tdt-0.6b-v3")

        if not os.path.exists(model_cache_dir):
            raise RuntimeError(
                f"Parakeet model not found at {model_cache_dir}. "
                f"Run ./setup_models.sh to download models first."
            )

        os.environ['HF_HOME'] = external_hf_dir
        logger.info(f"Using HuggingFace cache: {external_hf_dir}")

        # Load model directly onto GPU
        self.model = nemo_asr.models.ASRModel.from_pretrained(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Disable CUDA graphs for thread-safety (required for concurrent processing)
        try:
            if hasattr(self.model, 'decoding') and hasattr(self.model.decoding, 'decoding'):
                decoding = self.model.decoding.decoding
                if hasattr(decoding, 'decoding_computer'):
                    dc = decoding.decoding_computer
                    if hasattr(dc, 'force_cuda_graphs_mode'):
                        dc.force_cuda_graphs_mode("no_graphs")
                        logger.info("Disabled CUDA graphs using force_cuda_graphs_mode('no_graphs')")
                    elif hasattr(dc, 'CudaGraphsMode'):
                        dc.cuda_graphs_mode = dc.CudaGraphsMode.NO_GRAPHS
                        logger.info("Disabled CUDA graphs by setting CudaGraphsMode.NO_GRAPHS")
        except Exception as e:
            logger.warning(f"Could not disable CUDA graphs: {e}")

        logger.info(f"Parakeet model loaded on {self.device}")

    def unload_model(self):
        """Unload Parakeet model and free GPU memory."""
        if self.model is None:
            return

        logger.info("Unloading Parakeet model...")

        # Clear any CUDA graphs that may be holding memory
        try:
            if hasattr(self.model, 'decoding') and hasattr(self.model.decoding, 'decoding'):
                decoding = self.model.decoding.decoding
                if hasattr(decoding, 'decoding_computer'):
                    dc = decoding.decoding_computer
                    if hasattr(dc, 'cuda_graphs_created'):
                        dc.cuda_graphs_created = False
                    if hasattr(dc, 'full_graph'):
                        dc.full_graph = None
        except Exception as e:
            logger.warning(f"Failed to clear CUDA graphs: {e}")

        # Move model to CPU first to release GPU memory
        try:
            self.model.cpu()
        except Exception as e:
            logger.warning(f"Failed to move model to CPU: {e}")

        # Delete model reference
        del self.model
        self.model = None

        # Force garbage collection to release any circular references
        import gc
        gc.collect()

        # Clear CUDA cache
        torch.cuda.empty_cache()

        logger.info("Parakeet model unloaded, GPU memory freed")

    def transcribe(self, audio_file: str, chunk_duration: int = 300, **kwargs) -> Tuple[str, Dict, List[Dict]]:
        """
        Transcribe audio using Parakeet.

        For long audio files, splits into chunks to avoid GPU OOM errors.
        Parakeet's attention mechanism requires ~21GB for 25min audio,
        so we chunk into smaller segments (default 5 min) and merge results.

        Args:
            audio_file: Path to audio/video file
            chunk_duration: Max chunk duration in seconds (default 300 = 5 min)

        Returns:
            Tuple of (text, transcript_data, timestamped_segments)
        """
        import soundfile as sf
        import tempfile
        import subprocess

        if self.model is None:
            self.load_model()

        logger.info(f"Transcribing with Parakeet: {audio_file}")

        # Check audio duration
        try:
            info = sf.info(audio_file)
            audio_duration = info.duration
        except Exception as e:
            logger.warning(f"Could not get audio duration: {e}, assuming short file")
            audio_duration = 0

        # If audio is short enough, transcribe directly
        if audio_duration <= chunk_duration:
            logger.info(f"Audio duration {audio_duration:.1f}s <= {chunk_duration}s, transcribing directly")
            return self._transcribe_single(audio_file)

        # For long audio, chunk it to avoid OOM
        logger.info(f"Audio duration {audio_duration:.1f}s > {chunk_duration}s, chunking into {chunk_duration}s segments")

        all_segments = []
        all_text_parts = []
        chunk_offset = 0.0
        chunk_index = 0

        while chunk_offset < audio_duration:
            chunk_end = min(chunk_offset + chunk_duration, audio_duration)
            logger.info(f"Processing chunk {chunk_index + 1}: {chunk_offset:.1f}s - {chunk_end:.1f}s")

            # Extract chunk to temp file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                chunk_file = tmp.name

            try:
                # Use ffmpeg to extract chunk
                cmd = [
                    'ffmpeg', '-y', '-i', audio_file,
                    '-ss', str(chunk_offset),
                    '-t', str(chunk_duration),
                    '-ac', '1', '-ar', '16000',
                    chunk_file
                ]
                result = subprocess.run(cmd, capture_output=True, timeout=120)
                if result.returncode != 0:
                    logger.error(f"FFmpeg chunk extraction failed: {result.stderr.decode()}")
                    chunk_offset = chunk_end
                    chunk_index += 1
                    continue

                # Transcribe chunk
                text, transcript_data, _ = self._transcribe_single(chunk_file)

                # Adjust timestamps by chunk offset
                for seg in transcript_data.get('segments', []):
                    seg['start'] += chunk_offset
                    seg['end'] += chunk_offset
                    all_segments.append(seg)

                all_text_parts.append(text)

            finally:
                # Clean up temp file
                if os.path.exists(chunk_file):
                    os.remove(chunk_file)

            chunk_offset = chunk_end
            chunk_index += 1

            # Clear GPU memory between chunks
            torch.cuda.empty_cache()

        # Merge results
        full_text = ' '.join(all_text_parts)

        # Create timestamped segments from word-level data
        timestamped_segments = self._create_display_segments(all_segments)

        transcript_data = {
            "segments": all_segments,
            "language": "en"
        }

        logger.info(f"Parakeet chunked transcription complete: {len(full_text)} chars, {len(all_segments)} word segments, {chunk_index} chunks")

        return full_text, transcript_data, timestamped_segments

    def _transcribe_single(self, audio_file: str) -> Tuple[str, Dict, List[Dict]]:
        """Transcribe a single audio file (no chunking)."""
        output = self.model.transcribe(
            audio=[audio_file],
            return_hypotheses=True,
            verbose=False
        )

        if not output or len(output) == 0:
            logger.warning("Parakeet returned empty output")
            return "", {"segments": [], "language": "en"}, []

        # Extract full text
        hyp = output[0]
        full_text = hyp.text if hasattr(hyp, 'text') else str(hyp)

        # Extract word-level timestamps from Parakeet output
        segments = self._extract_word_timestamps(hyp)

        if not segments:
            # Fallback: single segment with no timing
            logger.warning("No timestamps extracted, using single segment")
            segments = [{
                "start": 0,
                "end": 0,
                "text": full_text
            }]

        # Create display segments
        timestamped_segments = self._create_display_segments(segments)

        # Format transcript_data
        transcript_data = {
            "segments": segments,
            "language": "en"
        }

        logger.info(f"Parakeet transcription complete: {len(full_text)} chars, {len(segments)} word segments")

        return full_text, transcript_data, timestamped_segments

    def _extract_word_timestamps(self, hyp) -> List[Dict]:
        """Extract word-level timestamps from Parakeet hypothesis."""
        segments = []

        words = getattr(hyp, 'words', None)
        timestamps = getattr(hyp, 'timestamp', None)
        y_sequence = getattr(hyp, 'y_sequence', None)

        if not words or timestamps is None or y_sequence is None or len(timestamps) == 0:
            return segments

        timestamps_list = timestamps.cpu().tolist() if hasattr(timestamps, 'cpu') else list(timestamps)
        y_seq = y_sequence.cpu().tolist() if hasattr(y_sequence, 'cpu') else list(y_sequence)

        # DEBUG: Log raw timestamp data to understand the format
        logger.info(f"DEBUG: timestamps_list length={len(timestamps_list)}, first 10: {timestamps_list[:10]}")
        logger.info(f"DEBUG: timestamps_list last 10: {timestamps_list[-10:]}")
        logger.info(f"DEBUG: min={min(timestamps_list)}, max={max(timestamps_list)}")
        logger.info(f"DEBUG: words ({len(words)}): {words}")

        # Parakeet uses 40ms frames for acoustic features
        frame_duration = 0.04
        max_frame = max(timestamps_list) if timestamps_list else 1

        # Group tokens into words using tokenizer
        token_strs = []
        try:
            token_strs = [self.model.tokenizer.ids_to_tokens([t])[0] for t in y_seq]
        except Exception as e:
            logger.warning(f"Could not decode tokens: {e}")

        if token_strs and len(token_strs) == len(timestamps_list):
            # Build word-level timestamps by grouping tokens
            word_timestamps = []
            current_word_start = None
            current_word_end = None
            word_idx = 0

            for i, (token, frame_idx) in enumerate(zip(token_strs, timestamps_list)):
                time_sec = frame_idx * frame_duration
                is_word_start = token.startswith('▁') or i == 0

                if is_word_start and current_word_start is not None:
                    if word_idx < len(words):
                        word_timestamps.append({
                            "word": words[word_idx],
                            "start": current_word_start,
                            "end": current_word_end
                        })
                        word_idx += 1
                    current_word_start = time_sec

                if current_word_start is None:
                    current_word_start = time_sec
                current_word_end = time_sec

            # Don't forget the last word
            if current_word_start is not None and word_idx < len(words):
                word_timestamps.append({
                    "word": words[word_idx],
                    "start": current_word_start,
                    "end": current_word_end
                })

            # Create word-level segments
            for wt in word_timestamps:
                segments.append({
                    "start": wt["start"],
                    "end": wt["end"],
                    "text": wt["word"]
                })

            logger.info(f"Extracted {len(segments)} word timestamps from {len(timestamps_list)} tokens")
        else:
            # Fallback: distribute timestamps evenly across words
            logger.warning("Token decoding failed, using simple word distribution")
            if words and max_frame > 0:
                total_duration = max_frame * frame_duration
                word_duration = total_duration / len(words)
                for i, word in enumerate(words):
                    segments.append({
                        "start": i * word_duration,
                        "end": (i + 1) * word_duration,
                        "text": word
                    })

        return segments

    def _create_display_segments(self, word_segments: List[Dict], segment_duration: float = 30.0) -> List[Dict]:
        """Group word-level segments into display segments (~30 seconds each)."""
        if not word_segments:
            return [{"text": "", "start": 0, "end": 0, "timestamp": "0:00"}]

        def fmt(s):
            s = int(s)
            h, m, sec = s // 3600, (s % 3600) // 60, s % 60
            return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"

        timestamped_segments = []
        current_segment_words = []
        current_segment_start = 0.0

        for i, seg in enumerate(word_segments):
            if not current_segment_words:
                current_segment_start = seg["start"]

            current_segment_words.append(seg["text"])

            segment_end = seg["end"]
            is_last = (i == len(word_segments) - 1)
            duration = segment_end - current_segment_start

            if duration >= segment_duration or is_last:
                segment_text = " ".join(current_segment_words)
                timestamped_segments.append({
                    "text": segment_text,
                    "start": current_segment_start,
                    "end": segment_end,
                    "timestamp": f"{fmt(current_segment_start)}-{fmt(segment_end)}"
                })
                current_segment_words = []

        logger.info(f"Created {len(timestamped_segments)} display segments")
        return timestamped_segments


# =============================================================================
# SINGLETON PATTERN
# =============================================================================

# Global state for singleton pattern
_loaded_engine: Optional[ParakeetEngine] = None


def get_engine(**kwargs) -> ParakeetEngine:
    """
    Get or create Parakeet engine instance.

    Uses singleton pattern - only one engine loaded at a time.

    Args:
        **kwargs: Engine parameters

    Returns:
        ParakeetEngine instance
    """
    global _loaded_engine

    # Return cached engine if already loaded
    if _loaded_engine is not None:
        logger.debug("Returning cached Parakeet engine")
        return _loaded_engine

    # Create new engine
    _loaded_engine = ParakeetEngine(**kwargs)
    logger.info("Created new Parakeet engine")

    return _loaded_engine


def transcribe(audio_file: str, chunk_duration: int = 300, **kwargs) -> Tuple[str, Dict, List[Dict]]:
    """
    High-level transcription function with automatic engine management.

    Args:
        audio_file: Path to audio/video file
        chunk_duration: Max chunk duration in seconds (default 300 = 5 min)
        **kwargs: Additional engine parameters

    Returns:
        Tuple of (text, transcript_data, timestamped_segments)

    Example:
        text, data, segments = transcribe("audio.mp3", chunk_duration=300)
    """
    engine = get_engine(**kwargs)
    engine.load_model()

    try:
        result = engine.transcribe(audio_file, chunk_duration=chunk_duration, **kwargs)
        return result
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise


def shutdown_engine():
    """
    Shutdown the loaded engine and free GPU memory.

    Call this when completely done with transcription.
    """
    global _loaded_engine

    if _loaded_engine is not None:
        logger.info("Shutting down Parakeet engine")
        _loaded_engine.unload_model()
        _loaded_engine = None

    # Final GPU cleanup
    torch.cuda.empty_cache()
    logger.info("Transcription engine shutdown complete")


def get_engine_info() -> Optional[Dict]:
    """
    Get information about currently loaded engine.

    Returns:
        Dict with engine info or None if no engine loaded
    """
    if _loaded_engine is None:
        return None

    return {
        "engine": "parakeet",
        "model": _loaded_engine.model_name,
        "loaded": _loaded_engine.model is not None
    }


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) < 2:
        print("Usage: python transcription_engine.py <audio_file>")
        sys.exit(1)

    audio_file = sys.argv[1]

    logger.info(f"Testing Parakeet engine on {audio_file}")

    try:
        import time
        start = time.time()

        # Test high-level API
        text, transcript_data, timestamped_segments = transcribe(
            audio_file=audio_file,
            chunk_duration=300
        )

        elapsed = time.time() - start

        print(f"\n{'='*60}")
        print(f"Transcription complete in {elapsed:.1f}s")
        print(f"Text length: {len(text)} chars")
        print(f"Segments: {len(timestamped_segments)}")
        print(f"{'='*60}\n")
        print(f"First 500 chars:\n{text[:500]}")
        print(f"\n{'='*60}")

        # Show loaded engine info
        info = get_engine_info()
        if info:
            print(f"\nLoaded engine: {info}")

    finally:
        # Cleanup
        shutdown_engine()
