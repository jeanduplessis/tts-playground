"""
tts - Stream text-to-speech from the terminal using Kokoro via MLX-Audio.

Usage:
    tts --setup                          # Download model (run once)
    tts "Hello, how are you today?"
    tts "Good morning!" --speed 1.3
    echo "piped text" | tts
"""

import argparse
import sys

MODEL_ID = "mlx-community/Kokoro-82M-bf16"
VOICE = "af_sarah"
LANG_CODE = "a"
SAMPLE_RATE = 24000


def get_text(args: argparse.Namespace) -> str:
    """Get text from positional arg or stdin."""
    if args.text:
        return " ".join(args.text)

    if not sys.stdin.isatty():
        return sys.stdin.read().strip()

    # Interactive: read until EOF (Ctrl-D)
    print("Type text to speak (Ctrl-D when done):", file=sys.stderr)
    return sys.stdin.read().strip()


def setup() -> None:
    """Download and cache the model for offline use."""
    from huggingface_hub import snapshot_download

    print(f"Downloading model: {MODEL_ID}")
    path = snapshot_download(MODEL_ID)
    print(f"Model cached at: {path}")
    print("Setup complete. You can now use 'tts' offline.")


def _suppress_library_noise():
    """Silence all logging and progress bars from dependencies."""
    import logging
    import os
    import warnings

    # Prevent huggingface_hub from making network requests
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Disable tqdm progress bars
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"

    # Suppress all library loggers
    for name in [
        "huggingface_hub",
        "transformers",
        "mlx_audio",
        "mlx",
        "tqdm",
        "filelock",
        "urllib3",
    ]:
        logging.getLogger(name).setLevel(logging.CRITICAL)

    # Suppress Python warnings (e.g. tokenizer regex warnings)
    warnings.filterwarnings("ignore")


def _check_model_cached() -> bool:
    """Check if the model is already downloaded."""
    try:
        from huggingface_hub import try_to_load_from_cache
        result = try_to_load_from_cache(MODEL_ID, "config.json")
        return result is not None and isinstance(result, str)
    except Exception:
        return False


def stream_and_play(text: str, speed: float, save: str | None) -> None:
    """Load model, generate audio with streaming, play via sounddevice."""
    import contextlib
    import io
    import numpy as np

    try:
        import sounddevice as sd
    except ImportError:
        print("Error: sounddevice not installed. Run: pip install sounddevice", file=sys.stderr)
        sys.exit(1)

    _suppress_library_noise()

    if not _check_model_cached():
        print("Error: model not downloaded. Run 'tts --setup' first.", file=sys.stderr)
        sys.exit(1)

    # Import and load model with all output suppressed
    devnull = io.StringIO()
    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
        from mlx_audio.tts.utils import load_model
        model = load_model(MODEL_ID)

    import queue
    import threading

    # ---- gapless callback player ----
    audio_queue = queue.Queue()
    finished = threading.Event()

    leftover = np.array([], dtype=np.float32)

    def callback(outdata, frames, time_info, status):
        nonlocal leftover
        needed = frames
        written = 0

        if len(leftover) > 0:
            n = min(len(leftover), needed)
            outdata[written:written + n, 0] = leftover[:n]
            leftover = leftover[n:]
            written += n
            needed -= n

        while needed > 0:
            try:
                chunk = audio_queue.get_nowait()
            except queue.Empty:
                break
            if chunk is None:
                outdata[written:, 0] = 0
                raise sd.CallbackStop
            n = min(len(chunk), needed)
            outdata[written:written + n, 0] = chunk[:n]
            if len(chunk) > n:
                leftover = chunk[n:]
            written += n
            needed -= n

        if needed > 0:
            outdata[written:, 0] = 0

    stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=callback,
        blocksize=1024,
        finished_callback=finished.set,
    )

    all_chunks = []

    stream.start()

    # Kokoro prints "Creating new KokoroPipeline" on the first iteration.
    # Suppress stdout/stderr for the generator init + first chunk, then stream normally.
    gen = model.generate(
        text=text,
        voice=VOICE,
        lang_code=LANG_CODE,
        speed=speed,
        stream=True,
        streaming_interval=0.32,
    )

    # Consume first chunk with output suppressed (triggers pipeline init)
    first_result = None
    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
        first_result = next(gen, None)

    import itertools
    results = itertools.chain([first_result], gen) if first_result else gen

    for result in results:
        if hasattr(result.audio, "tolist"):
            data = np.array(result.audio.tolist(), dtype=np.float32)
        else:
            data = np.array(result.audio, dtype=np.float32)

        audio_queue.put(data)
        if save:
            all_chunks.append(data)

    # signal end and wait for playback to drain
    audio_queue.put(None)
    finished.wait()
    stream.close()

    # optionally save
    if save and all_chunks:
        try:
            import soundfile as sf
        except ImportError:
            print("Warning: soundfile not installed, cannot save. Run: pip install soundfile", file=sys.stderr)
            return
        combined = np.concatenate(all_chunks)
        sf.write(save, combined, SAMPLE_RATE)
        print(f"Saved: {save}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        prog="tts",
        description="Stream text-to-speech from the terminal (Kokoro, af_sarah)",
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Text to speak (or pipe via stdin)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed 0.5-2.0 (default: 1.0)",
    )
    parser.add_argument(
        "--save",
        metavar="FILE",
        help="Also save audio to a WAV file",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Download the model for offline use (run once)",
    )
    args = parser.parse_args()

    if args.setup:
        setup()
        return

    text = get_text(args)
    if not text:
        print("Error: no text provided.", file=sys.stderr)
        sys.exit(1)

    stream_and_play(text, args.speed, args.save)
