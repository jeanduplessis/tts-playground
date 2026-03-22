#!/usr/bin/env bash
#
# Test script for TTS models on Apple Silicon using MLX-Audio CLI.
# Supports Qwen3-TTS (CustomVoice, VoiceDesign, Base) and Kokoro.
#
# Prerequisites:
#   pip install mlx-audio
#
# Usage:
#   ./test.sh                                    # Default: Qwen3 CustomVoice, Ryan
#   ./test.sh --engine kokoro                    # Kokoro with af_heart voice
#   ./test.sh --engine kokoro --voice af_bella   # Kokoro with specific voice
#   ./test.sh --voice Serena                     # Qwen3 with different voice
#   ./test.sh --text "Custom text to speak"      # Custom text
#   ./test.sh --play                             # Play audio as it generates
#
# Requires Apple Silicon (M1/M2/M3/M4).

set -euo pipefail

# Defaults
ENGINE="qwen3"
MODEL_TYPE="custom"
MODEL_SIZE="1.7B"
VOICE=""
LANGUAGE="English"
SPEED=""
INSTRUCT=""
OUTPUT_DIR="./output"
TEXT=""
PLAY=false

# Model ID resolver (compatible with Bash 3.2 on macOS)
resolve_model_id() {
    local engine="$1"
    local key="$2"
    case "${engine}-${key}" in
        qwen3-custom-1.7B) echo "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit" ;;
        qwen3-custom-0.6B) echo "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit" ;;
        qwen3-design-1.7B) echo "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit" ;;
        qwen3-clone-1.7B)  echo "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit" ;;
        qwen3-clone-0.6B)  echo "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit" ;;
        kokoro-*)           echo "mlx-community/Kokoro-82M-bf16" ;;
        *)                  echo "" ;;
    esac
}

# Default voice per engine
default_voice() {
    case "$1" in
        qwen3)  echo "Ryan" ;;
        kokoro) echo "af_heart" ;;
    esac
}

# Language code for CLI --lang_code
resolve_lang_code() {
    local engine="$1"
    local language="$2"
    if [[ "$engine" == "kokoro" ]]; then
        # Kokoro uses single-letter codes: a=American, b=British, e=Spanish,
        # f=French, h=Hindi, i=Italian, j=Japanese, p=Portuguese, z=Chinese
        case "${language,,}" in
            american|english|en) echo "a" ;;
            british)             echo "b" ;;
            spanish|es)          echo "e" ;;
            french|fr)           echo "f" ;;
            hindi|hi)            echo "h" ;;
            italian|it)          echo "i" ;;
            japanese|ja)         echo "j" ;;
            portuguese|pt)       echo "p" ;;
            chinese|zh)          echo "z" ;;
            a|b|e|f|h|i|j|p|z)  echo "$language" ;;
            *)                   echo "a" ;;
        esac
    else
        echo "${language:0:2}"
    fi
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine)     ENGINE="$2";     shift 2 ;;
        --model)      MODEL_TYPE="$2"; shift 2 ;;
        --size)       MODEL_SIZE="$2"; shift 2 ;;
        --voice)      VOICE="$2";      shift 2 ;;
        --language)   LANGUAGE="$2";   shift 2 ;;
        --speed)      SPEED="$2";      shift 2 ;;
        --instruct)   INSTRUCT="$2";   shift 2 ;;
        --text)       TEXT="$2";       shift 2 ;;
        --output)     OUTPUT_DIR="$2"; shift 2 ;;
        --play)       PLAY=true;       shift ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --engine ENGINE   TTS engine: qwen3, kokoro (default: qwen3)"
            echo "  --model TYPE      Qwen3 model type: custom, design, clone (default: custom)"
            echo "  --size SIZE       Qwen3 model size: 0.6B, 1.7B (default: 1.7B)"
            echo "  --voice NAME      Voice name (default: Ryan for qwen3, af_heart for kokoro)"
            echo "  --language LANG   Language (default: English)"
            echo "  --speed SPEED     Speech speed, kokoro only (default: 1.0, range: 0.5-2.0)"
            echo "  --instruct TEXT   Style/voice description (qwen3 only)"
            echo "  --text TEXT       Custom text to synthesize"
            echo "  --output DIR      Output directory (default: ./output)"
            echo "  --play            Play audio during generation"
            echo "  -h, --help        Show this help"
            echo ""
            echo "Qwen3-TTS voices (9 voices):"
            echo "  Male:   Ryan, Aiden, Eric, Dylan, Uncle_Fu"
            echo "  Female: Serena, Vivian, Ono_Anna, Sohee"
            echo ""
            echo "Kokoro voices (54 voices):"
            echo "  American English:"
            echo "    Female: af_alloy, af_aoede, af_bella, af_heart, af_jessica, af_kore,"
            echo "            af_nicole, af_nova, af_river, af_sarah, af_sky"
            echo "    Male:   am_adam, am_echo, am_eric, am_fenrir, am_liam, am_michael,"
            echo "            am_onyx, am_puck, am_santa"
            echo "  British English:"
            echo "    Female: bf_alice, bf_emma, bf_isabella, bf_lily"
            echo "    Male:   bm_daniel, bm_fable, bm_george, bm_lewis"
            echo "  Other: ef_dora, em_alex, ff_siwis, hf_alpha, hf_beta, hm_omega,"
            echo "         hm_psi, if_sara, im_nicola, jf_alpha, jf_gongitsune,"
            echo "         jf_nezumi, jf_tebukuro, jm_kumo, pf_dora, pm_alex, pm_santa,"
            echo "         zf_xiaobei, zf_xiaoni, zf_xiaoxiao, zf_xiaoyi, zm_yunjian,"
            echo "         zm_yunxi, zm_yunxia, zm_yunyang"
            echo ""
            echo "Examples:"
            echo "  $0                                                    # Qwen3 default"
            echo "  $0 --engine kokoro --play                             # Kokoro with playback"
            echo "  $0 --engine kokoro --voice bf_emma --language british  # British voice"
            echo "  $0 --engine kokoro --voice af_bella --speed 1.3       # Faster speech"
            echo "  $0 --voice Serena --text 'Hello world'                # Qwen3 custom text"
            echo "  $0 --model design --instruct 'A warm female voice'    # Qwen3 voice design"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Apply default voice if not specified
if [[ -z "$VOICE" ]]; then
    VOICE="$(default_voice "$ENGINE")"
fi

# Check dependencies
if ! python3 -c "import mlx_audio" 2>/dev/null; then
    echo "Error: mlx-audio not installed. Install with: pip install mlx-audio"
    exit 1
fi

# Resolve model ID
MODEL_KEY="${MODEL_TYPE}-${MODEL_SIZE}"
MODEL_ID="$(resolve_model_id "$ENGINE" "$MODEL_KEY")"
if [[ -z "$MODEL_ID" ]]; then
    echo "Error: No model available for engine=${ENGINE} type=${MODEL_TYPE} size=${MODEL_SIZE}"
    exit 1
fi

LANG_CODE="$(resolve_lang_code "$ENGINE" "$LANGUAGE")"

mkdir -p "$OUTPUT_DIR"

# Timestamp for unique filenames
TS=$(date +%Y%m%d_%H%M%S)

# ------------------------------------------------------------------
# Helper: run mlx_audio.tts.generate
# ------------------------------------------------------------------
synthesize() {
    local text="$1"
    local label="$2"
    local outfile="${OUTPUT_DIR}/${TS}_${label}.wav"

    echo "------------------------------------------------------------"
    echo "Test: ${label}"
    echo "  Engine: ${ENGINE}  Model: ${MODEL_ID}"
    echo "  Voice:  ${VOICE}"
    echo "  Text:   ${text}"
    echo "  Output: ${outfile}"
    echo ""

    local cmd=(python3 -m mlx_audio.tts.generate
        --model "$MODEL_ID"
        --text "$text"
        --lang_code "$LANG_CODE"
        --file_prefix "${outfile%.wav}"
        --voice "$VOICE"
    )

    # Speed control
    if [[ -n "$SPEED" ]]; then
        cmd+=(--speed "$SPEED")
    fi

    # Instruct (qwen3 only)
    if [[ -n "$INSTRUCT" ]]; then
        cmd+=(--instruct "$INSTRUCT")
    fi

    # Stream playback via mlx-audio's built-in --play flag
    if $PLAY; then
        cmd+=(--play)
    fi

    local start_time end_time duration
    start_time=$(python3 -c "import time; print(int(time.time()*1e9))")

    "${cmd[@]}" 2>&1

    end_time=$(python3 -c "import time; print(int(time.time()*1e9))")
    duration=$(( (end_time - start_time) / 1000000 ))

    # The CLI may add a suffix like _0.wav
    local actual_file
    actual_file=$(ls "${outfile%.wav}"*.wav 2>/dev/null | head -1)

    if [[ -n "$actual_file" && -f "$actual_file" ]]; then
        local size
        size=$(wc -c < "$actual_file" | tr -d ' ')
        echo "  Result: OK (${size} bytes, ${duration}ms)"
        echo "  File:   ${actual_file}"
    else
        echo "  Result: FAILED - no output file generated"
    fi
    echo ""
}

# ------------------------------------------------------------------
# Run tests
# ------------------------------------------------------------------
echo "============================================================"
echo " TTS MLX Test Suite (Apple Silicon)"
echo " Engine: ${ENGINE}  Model: ${MODEL_ID}"
echo " Voice:  ${VOICE}"
echo "============================================================"
echo ""

if [[ -n "$TEXT" ]]; then
    # Custom text mode
    synthesize "$TEXT" "custom"
else
    # Test suite
    synthesize "Hello, this is a test of the text to speech system." \
        "basic"

    synthesize "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs." \
        "pangram"

    synthesize "Today's weather forecast calls for partly cloudy skies with a high of 72 degrees Fahrenheit. There is a 30 percent chance of rain in the afternoon." \
        "weather"

    synthesize "To be, or not to be, that is the question. Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles." \
        "shakespeare"

    synthesize "First, preheat your oven to 350 degrees. Next, combine the flour, sugar, and eggs in a large bowl. Then, pour the mixture into a greased baking pan and bake for 25 minutes." \
        "instructions"
fi

echo "============================================================"
echo " All tests complete. Output files in: ${OUTPUT_DIR}/"
echo "============================================================"
ls -lh "${OUTPUT_DIR}/"*"${TS}"*.wav 2>/dev/null || echo "(no output files)"
