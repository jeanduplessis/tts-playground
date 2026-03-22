#!/usr/bin/env python3
"""
Test script for TTS models on Apple Silicon using MLX-Audio.

Supports Qwen3-TTS (CustomVoice, VoiceDesign, Base) and Kokoro (82M).
Runs models locally via the mlx_audio library, generating speech from
text and saving the output as WAV files.

Prerequisites:
    pip install mlx-audio soundfile
    pip install sounddevice          # Optional: for gapless real-time streaming playback

Usage:
    python test_tts.py                                      # Default: Qwen3 CustomVoice, Ryan
    python test_tts.py --play                               # Generate and play audio
    python test_tts.py --engine kokoro --play                # Kokoro with playback
    python test_tts.py --engine kokoro --voice af_bella      # Kokoro with specific voice
    python test_tts.py --engine kokoro --all-voices          # Test all 54 Kokoro voices
    python test_tts.py --voice Serena                        # Qwen3 different voice
    python test_tts.py --all-voices                          # Test all 9 Qwen3 voices
    python test_tts.py --model-type design --instruct "A warm female voice with a calm tone"
    python test_tts.py --model-type clone --ref-audio voices/sample/reference.wav --ref-text "transcript"
    python test_tts.py --model-size 0.6B                    # Qwen3 smaller/faster model
"""

import argparse
import os
import sys
import time
from pathlib import Path

try:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model
    from mlx_audio.tts.generate import generate_audio
except ImportError:
    print("Error: mlx-audio is not installed.")
    print("Install with: pip install mlx-audio")
    print()
    print("Note: mlx-audio requires Apple Silicon (M1/M2/M3/M4).")
    sys.exit(1)

try:
    import soundfile as sf
except ImportError:
    print("Error: soundfile is not installed.")
    print("Install with: pip install soundfile")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
QWEN3_MODELS = {
    "custom": {
        "1.7B": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
        "0.6B": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
    },
    "design": {
        "1.7B": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
    },
    "clone": {
        "1.7B": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
        "0.6B": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
    },
}

KOKORO_MODEL = "mlx-community/Kokoro-82M-bf16"

QWEN3_VOICES = {
    "male": ["Ryan", "Aiden", "Eric", "Dylan", "Uncle_Fu"],
    "female": ["Serena", "Vivian", "Ono_Anna", "Sohee"],
}

KOKORO_VOICES = {
    "american_female": [
        "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica",
        "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    ],
    "american_male": [
        "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
        "am_michael", "am_onyx", "am_puck", "am_santa",
    ],
    "british_female": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily"],
    "british_male": ["bm_daniel", "bm_fable", "bm_george", "bm_lewis"],
    "spanish": ["ef_dora", "em_alex", "em_santa"],
    "french": ["ff_siwis"],
    "hindi": ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"],
    "italian": ["if_sara", "im_nicola"],
    "japanese": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"],
    "portuguese": ["pf_dora", "pm_alex", "pm_santa"],
    "chinese": [
        "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
        "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang",
    ],
}

# Kokoro language code mapping
KOKORO_LANG_CODES = {
    "english": "a", "american": "a", "en": "a",
    "british": "b",
    "spanish": "e", "es": "e",
    "french": "f", "fr": "f",
    "hindi": "h", "hi": "h",
    "italian": "i", "it": "i",
    "japanese": "j", "ja": "j",
    "portuguese": "p", "pt": "p",
    "chinese": "z", "zh": "z",
}

TEST_SENTENCES = [
    ("basic", "Hello, this is a test of the text to speech system."),
    ("pangram", "The quick brown fox jumps over the lazy dog."),
    (
        "weather",
        "Today's forecast calls for partly cloudy skies with a high of "
        "72 degrees Fahrenheit and a 30 percent chance of rain.",
    ),
    (
        "emotion",
        "I can't believe it! That's absolutely wonderful news! "
        "I'm so happy for you!",
    ),
    (
        "technical",
        "The server responded with HTTP status code 404, "
        "indicating the requested resource was not found.",
    ),
    (
        "question",
        "Have you ever wondered what it would be like to travel "
        "to the edge of the observable universe?",
    ),
]


# ---------------------------------------------------------------------------
# Streaming audio playback
# ---------------------------------------------------------------------------
def get_audio_player():
    """
    Return the best available audio playback backend.
    Prefers sounddevice (callback-based, gapless) over afplay (post-generation).
    """
    try:
        import sounddevice  # noqa: F401
        return "sounddevice"
    except ImportError:
        return "afplay"


class StreamingPlayer:
    """
    Gapless streaming audio player using sounddevice.

    Uses a callback-based OutputStream with a thread-safe queue.
    The audio device pulls samples at a steady rate from the queue,
    eliminating gaps between chunks that cause stuttering.
    """

    def __init__(self, sample_rate: int = 24000, channels: int = 1):
        import queue
        import threading
        import numpy as np
        import sounddevice as sd

        self.sample_rate = sample_rate
        self.channels = channels
        self._queue = queue.Queue()
        self._finished = threading.Event()
        self._np = np
        self._sd = sd

        # Ring buffer for partial reads: leftover samples from the previous
        # callback that didn't fill a complete output frame.
        self._leftover = np.array([], dtype=np.float32)

        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="float32",
            callback=self._callback,
            blocksize=1024,
            finished_callback=self._finished.set,
        )
        self._stream.start()

    def _callback(self, outdata, frames, time_info, status):
        """
        Called by sounddevice from a real-time audio thread.
        Fills outdata from queued chunks. Writes silence if the queue
        is temporarily empty (generation slower than real-time).
        """
        np = self._np
        needed = frames
        written = 0

        # Drain leftover from previous callback first
        if len(self._leftover) > 0:
            n = min(len(self._leftover), needed)
            outdata[written:written + n, 0] = self._leftover[:n]
            self._leftover = self._leftover[n:]
            written += n
            needed -= n

        # Pull from queue
        while needed > 0:
            try:
                chunk = self._queue.get_nowait()
            except Exception:
                break
            if chunk is None:
                # Sentinel: generation done, fill rest with silence and stop
                outdata[written:, 0] = 0
                raise self._sd.CallbackStop
            n = min(len(chunk), needed)
            outdata[written:written + n, 0] = chunk[:n]
            if len(chunk) > n:
                self._leftover = chunk[n:]
            written += n
            needed -= n

        # If we couldn't fill the buffer, pad with silence (underrun)
        if needed > 0:
            outdata[written:, 0] = 0

    def play_chunk(self, audio_chunk) -> None:
        """Enqueue an audio chunk for gapless playback."""
        np = self._np
        if hasattr(audio_chunk, "tolist"):
            data = np.array(audio_chunk.tolist(), dtype=np.float32)
        elif isinstance(audio_chunk, np.ndarray):
            data = audio_chunk.astype(np.float32)
        else:
            data = np.array(audio_chunk, dtype=np.float32)
        self._queue.put(data)

    def close(self) -> None:
        """Signal end of audio and wait for playback to finish."""
        self._queue.put(None)  # sentinel
        self._finished.wait()
        self._stream.close()


def play_with_afplay(path: Path) -> None:
    """Play a WAV file using macOS afplay (blocking)."""
    import subprocess
    subprocess.run(["afplay", str(path)], check=True)


# ---------------------------------------------------------------------------
# Synthesis helpers
# ---------------------------------------------------------------------------
def build_generate_kwargs(
    engine: str,
    model_type: str,
    text: str,
    voice: str,
    language: str,
    speed: float | None = None,
    instruct: str | None = None,
    ref_audio: str | None = None,
    ref_text: str | None = None,
) -> dict:
    """Build the kwargs dict for model.generate() based on engine and model type."""
    if engine == "kokoro":
        lang_code = KOKORO_LANG_CODES.get(language.lower(), "a")
        kwargs = dict(text=text, voice=voice, lang_code=lang_code)
        if speed is not None:
            kwargs["speed"] = speed
        return kwargs

    # Qwen3
    kwargs = dict(text=text, language=language)

    if model_type == "custom":
        kwargs["voice"] = voice
        if instruct:
            kwargs["instruct"] = instruct
    elif model_type == "design":
        kwargs["instruct"] = instruct or ""
    elif model_type == "clone":
        if not ref_audio or not ref_text:
            raise ValueError("Voice cloning requires --ref-audio and --ref-text")
        kwargs["ref_audio"] = ref_audio
        kwargs["ref_text"] = ref_text

    return kwargs


def synthesize(model, stream: bool = False, **kwargs):
    """
    Generate speech. When stream=True, yields chunks as they're produced.
    When stream=False, returns (audio, sample_rate).
    """
    if stream:
        return model.generate(**kwargs, stream=True, streaming_interval=0.32)
    else:
        results = list(model.generate(**kwargs))
        audio = results[0].audio
        sr = results[0].sample_rate if hasattr(results[0], "sample_rate") else 24000
        return audio, sr


def save_audio(audio, sr: int, output_path: Path) -> int:
    """Save audio array to WAV file. Returns file size in bytes."""
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert MLX array to numpy if needed
    if hasattr(audio, "tolist"):
        audio_np = np.array(audio.tolist(), dtype=np.float32)
    elif isinstance(audio, np.ndarray):
        audio_np = audio.astype(np.float32)
    else:
        audio_np = np.array(audio, dtype=np.float32)

    sf.write(str(output_path), audio_np, sr)
    return output_path.stat().st_size


def print_result(result: dict) -> None:
    """Pretty-print a synthesis result."""
    status = "OK" if result["success"] else "FAIL"
    label = result.get("voice") or result.get("label", "?")
    print(f"  [{status}] {label}")
    if result["success"]:
        print(
            f"        Generation: {result['duration_ms']}ms | "
            f"Audio: {result['audio_duration_s']:.2f}s | "
            f"Size: {result['file_size']} bytes"
        )
        print(f"        File: {result['output']}")
    else:
        print(f"        Error: {result.get('error', 'No audio data')}")
    print()


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------
def run_single_test(
    model,
    engine: str,
    model_type: str,
    text: str,
    output_path: Path,
    voice: str = "Ryan",
    language: str = "English",
    speed: float | None = None,
    instruct: str | None = None,
    ref_audio: str | None = None,
    ref_text: str | None = None,
    play: bool = False,
) -> dict:
    """Run a single TTS test and return results dict."""
    import numpy as np

    result = {
        "text": text,
        "voice": voice,
        "output": str(output_path),
        "success": False,
        "duration_ms": 0,
        "file_size": 0,
        "audio_duration_s": 0.0,
    }

    # Label for display
    if model_type == "design":
        result["voice"] = f"design({instruct[:30]}...)" if instruct and len(instruct) > 30 else f"design({instruct})"
    elif model_type == "clone" and ref_audio:
        result["voice"] = f"clone({Path(ref_audio).stem})"

    gen_kwargs = build_generate_kwargs(
        engine, model_type, text, voice, language, speed, instruct, ref_audio, ref_text,
    )

    player_type = get_audio_player() if play else None
    use_streaming = play and player_type == "sounddevice"

    start = time.monotonic()
    try:
        if use_streaming:
            # Stream chunks and play in real-time
            audio_chunks = []
            player = None
            for chunk_result in synthesize(model, stream=True, **gen_kwargs):
                sr = chunk_result.sample_rate if hasattr(chunk_result, "sample_rate") else 24000
                if player is None:
                    player = StreamingPlayer(sample_rate=sr)
                player.play_chunk(chunk_result.audio)
                audio_chunks.append(chunk_result.audio)
            if player:
                player.close()

            # Concatenate all chunks for saving
            all_np = []
            for c in audio_chunks:
                if hasattr(c, "tolist"):
                    all_np.append(np.array(c.tolist(), dtype=np.float32))
                else:
                    all_np.append(np.array(c, dtype=np.float32))
            audio = np.concatenate(all_np) if all_np else np.array([], dtype=np.float32)
        else:
            # Non-streaming: generate all at once
            audio, sr = synthesize(model, stream=False, **gen_kwargs)

        elapsed = time.monotonic() - start

        # Save to file
        file_size = save_audio(audio, sr, output_path)

        # Compute audio duration
        if hasattr(audio, "tolist"):
            audio_len = len(audio.tolist())
        elif isinstance(audio, np.ndarray):
            audio_len = len(audio)
        else:
            audio_len = len(audio)
        audio_duration = audio_len / sr

        result.update({
            "success": True,
            "duration_ms": int(elapsed * 1000),
            "file_size": file_size,
            "audio_duration_s": round(audio_duration, 2),
        })

        # Fallback: play completed file with afplay if sounddevice not available
        if play and not use_streaming:
            print("  Playing (afplay)...")
            play_with_afplay(output_path)

    except Exception as e:
        elapsed = time.monotonic() - start
        result["duration_ms"] = int(elapsed * 1000)
        result["error"] = str(e)

    return result


def run_tests(args: argparse.Namespace) -> None:
    engine = args.engine
    model_type = args.model_type
    model_size = args.model_size
    output_dir = Path(args.output)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # Resolve model ID
    if engine == "kokoro":
        model_id = KOKORO_MODEL
    else:
        if model_type not in QWEN3_MODELS:
            print(f"Error: Unknown model type '{model_type}'. Choose from: custom, design, clone")
            sys.exit(1)
        size_map = QWEN3_MODELS[model_type]
        if model_size not in size_map:
            available = ", ".join(size_map.keys())
            print(f"Error: {model_type} model not available in {model_size}. Available: {available}")
            sys.exit(1)
        model_id = size_map[model_size]

    print("=" * 60)
    print(" TTS MLX Test Suite (Apple Silicon)")
    print(f" Engine: {engine}")
    print(f" Model:  {model_id}")
    if engine == "qwen3":
        print(f" Type:   {model_type}")
    print(f" Output: {output_dir}/")
    print("=" * 60)
    print()

    # Load model
    size_hint = "~170MB" if engine == "kokoro" else "~3-5GB"
    print(f"Loading model (first run downloads {size_hint} from HuggingFace)...")
    load_start = time.monotonic()
    model = load_model(model_id)
    load_elapsed = time.monotonic() - load_start
    print(f"Model loaded in {load_elapsed:.1f}s")
    print()

    results = []

    if args.all_voices:
        # Test all voices for the engine
        if engine == "kokoro":
            all_voices = []
            for group in KOKORO_VOICES.values():
                all_voices.extend(group)
        else:
            if model_type != "custom":
                print("Warning: --all-voices only applies to custom model type, ignoring.")
                all_voices = []
            else:
                all_voices = QWEN3_VOICES["male"] + QWEN3_VOICES["female"]

        text = args.text or TEST_SENTENCES[0][1]
        print(f"Testing all {len(all_voices)} voices...")
        print(f"  Text: {text[:60]}{'...' if len(text) > 60 else ''}")
        print()

        for voice in all_voices:
            outfile = output_dir / f"{timestamp}_{voice.lower()}.wav"
            print(f"  Generating: {voice}...")
            result = run_single_test(
                model, engine, model_type, text, outfile,
                voice=voice, language=args.language,
                speed=args.speed, instruct=args.instruct,
                play=args.play,
            )
            print_result(result)
            results.append(result)

    elif args.text:
        # Single custom text
        outfile = output_dir / f"{timestamp}_{engine}_custom.wav"
        print(f"Synthesizing custom text...")
        trunc = args.text[:80]
        print(f"  Text: {trunc}{'...' if len(args.text) > 80 else ''}")
        print()
        result = run_single_test(
            model, engine, model_type, args.text, outfile,
            voice=args.voice, language=args.language,
            speed=args.speed, instruct=args.instruct,
            ref_audio=args.ref_audio, ref_text=args.ref_text,
            play=args.play,
        )
        print_result(result)
        results.append(result)

    else:
        # Standard test suite
        print(f"Running {len(TEST_SENTENCES)} test sentences...")
        print()

        for label, text in TEST_SENTENCES:
            outfile = output_dir / f"{timestamp}_{engine}_{label}.wav"
            print(f"  Test: {label}")
            trunc = text[:70]
            print(f"  Text: {trunc}{'...' if len(text) > 70 else ''}")
            result = run_single_test(
                model, engine, model_type, text, outfile,
                voice=args.voice, language=args.language,
                speed=args.speed, instruct=args.instruct,
                ref_audio=args.ref_audio, ref_text=args.ref_text,
                play=args.play,
            )
            result["label"] = label
            print_result(result)
            results.append(result)

    # Summary
    succeeded = sum(1 for r in results if r["success"])
    failed = len(results) - succeeded
    total_gen_ms = sum(r["duration_ms"] for r in results if r["success"])
    total_audio_s = sum(r["audio_duration_s"] for r in results if r["success"])

    print("=" * 60)
    print(" Summary")
    print(f"   Engine:               {engine}")
    print(f"   Model:                {model_id}")
    print(f"   Tests: {len(results)} ({succeeded} passed, {failed} failed)")
    if succeeded:
        print(f"   Total generation time: {total_gen_ms}ms ({total_gen_ms / 1000:.1f}s)")
        print(f"   Total audio duration:  {total_audio_s:.1f}s")
        print(f"   Avg generation time:   {total_gen_ms // succeeded}ms")
        rtf = (total_gen_ms / 1000) / total_audio_s if total_audio_s else 0
        print(f"   Real-time factor:      {rtf:.2f}x (lower is faster)")
    print(f"   Output directory:      {output_dir}/")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Test TTS models on Apple Silicon via MLX-Audio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Engines:
  qwen3    Qwen3-TTS (1.7B/0.6B) — high quality, 9 voices, voice design, voice cloning
  kokoro   Kokoro (82M) — fast, lightweight, 54 voices, 8 languages

Qwen3 model types:
  custom   CustomVoice with 9 preset voices (default)
  design   VoiceDesign from text descriptions (1.7B only)
  clone    Voice cloning from reference audio

Examples:
  %(prog)s                                             # Qwen3 default test suite
  %(prog)s --engine kokoro --play                      # Kokoro with playback
  %(prog)s --engine kokoro --voice bf_emma             # Kokoro British voice
  %(prog)s --engine kokoro --voice af_bella --speed 1.3
  %(prog)s --engine kokoro --all-voices                # Test all 54 Kokoro voices
  %(prog)s --voice Serena --instruct "Speak softly"    # Qwen3 with instruction
  %(prog)s --all-voices                                # Test all 9 Qwen3 voices
  %(prog)s --model-type design --instruct "A warm deep male voice"
  %(prog)s --model-type clone --ref-audio ref.wav --ref-text "transcript"
  %(prog)s --model-size 0.6B                           # Qwen3 faster, lower quality
""",
    )
    parser.add_argument(
        "--engine",
        choices=["qwen3", "kokoro"],
        default="qwen3",
        help="TTS engine (default: qwen3)",
    )
    parser.add_argument(
        "--model-type",
        choices=["custom", "design", "clone"],
        default="custom",
        help="Qwen3 model type (default: custom)",
    )
    parser.add_argument(
        "--model-size",
        choices=["0.6B", "1.7B"],
        default="1.7B",
        help="Qwen3 model size (default: 1.7B)",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Voice name (default: Ryan for qwen3, af_heart for kokoro)",
    )
    parser.add_argument(
        "--language",
        default="English",
        help="Language (default: English)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Speech speed, kokoro only (default: 1.0, range: 0.5-2.0)",
    )
    parser.add_argument(
        "--instruct",
        help="Style instruction (qwen3 custom) or voice description (qwen3 design)",
    )
    parser.add_argument(
        "--text",
        help="Custom text to synthesize",
    )
    parser.add_argument(
        "--all-voices",
        action="store_true",
        help="Test all voices for the selected engine",
    )
    parser.add_argument(
        "--ref-audio",
        help="Reference audio file for qwen3 voice cloning (3+ seconds WAV)",
    )
    parser.add_argument(
        "--ref-text",
        help="Transcript of the reference audio for qwen3 voice cloning",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play audio during generation (streams with sounddevice, or afplay fallback)",
    )
    parser.add_argument(
        "--output",
        default="./output",
        help="Output directory (default: ./output)",
    )
    args = parser.parse_args()

    # Apply default voice per engine
    if args.voice is None:
        args.voice = "af_heart" if args.engine == "kokoro" else "Ryan"

    # Validation
    if args.engine == "qwen3":
        if args.model_type == "design" and not args.instruct:
            parser.error("VoiceDesign requires --instruct with a voice description")
        if args.model_type == "clone" and (not args.ref_audio or not args.ref_text):
            parser.error("Voice cloning requires both --ref-audio and --ref-text")
        if args.model_type == "design" and args.model_size == "0.6B":
            parser.error("VoiceDesign is only available in 1.7B")

    run_tests(args)


if __name__ == "__main__":
    main()
