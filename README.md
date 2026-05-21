# Voice Agent Prototype

A fully local, end-to-end voice assistant implementing a complete ASR → VAD → LLM → TTS pipeline. No cloud required.

## How it works

1. **VAD** — WebRTC Voice Activity Detection listens for speech onset and auto-stops on silence
2. **ASR** — `faster-whisper` transcribes the captured audio locally (no API call)
3. **LLM** — Ollama streams a response from a local language model
4. **TTS** — macOS `say` command speaks the reply as it streams in, sentence by sentence

## Stack

- Python
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — local Whisper ASR
- [webrtcvad](https://github.com/wiseman/py-webrtcvad) — voice activity detection
- [sounddevice](https://python-sounddevice.readthedocs.io/) — microphone capture
- [Ollama](https://ollama.com/) — local LLM inference
- macOS `say` — system TTS

## Requirements

```bash
pip install faster-whisper webrtcvad sounddevice numpy ollama
```

Ollama must be running locally with a model pulled, e.g.:

```bash
ollama pull qwen2.5:1.5b
```

## Usage

```bash
python src/run.py
```

Press **Enter** to start recording. The agent auto-stops when you pause speaking, transcribes, generates a response, and speaks it back.

Set a different Ollama model via env var:

```bash
OLLAMA_MODEL=llama3.2 python src/run.py
```
