# tts

A command-line tool that streams text-to-speech audio on Apple Silicon using [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (82M) via [MLX-Audio](https://github.com/Blaizzy/mlx-audio). Runs entirely offline after initial setup.

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4)
- Python 3.11-3.13
- [espeak-ng](https://github.com/espeak-ng/espeak-ng) (for phoneme processing)

## Install

```bash
brew install espeak-ng pipx
pipx install . --python /opt/homebrew/opt/python@3.12/bin/python3.12
```

Then download the model (~361MB, one-time):

```bash
tts --setup
```

## Usage

```
tts "Hello, how are you today?"
```

### Options

```
tts "Faster speech" --speed 1.3
tts "Save to file" --save output.wav
echo "Piped input" | tts
```

| Flag | Description |
|---|---|
| `--speed SPEED` | Speech speed, 0.5 to 2.0 (default: 1.0) |
| `--save FILE` | Save audio to a WAV file in addition to playing |
| `--setup` | Download the model for offline use |

### Pipe from other commands

```bash
curl -s https://example.com | tts
cat article.txt | tts
```

### Interactive mode

```bash
tts
# Type text, then Ctrl-D to speak
```

## Update

```bash
pipx install . --python /opt/homebrew/opt/python@3.12/bin/python3.12 --force
```

## Uninstall

```bash
pipx uninstall speak
```
