import os
import time
import subprocess
import collections

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel
import ollama

# -------------------------
# CONFIG
# -------------------------

SAMPLE_RATE = 16000
CHANNELS = 1

# Whisper model (fastest option)
WHISPER_MODEL = "tiny"  # use "tiny.en" if you're ONLY speaking English
LANGUAGE = "en"

# Ollama model
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. "
    "Reply in under 12 words. "
    "Be natural and conversational."
)

# -------------------------
# TTS (macOS built-in)
# -------------------------


def speak(text: str) -> None:
    text = text.strip()
    if text:
        subprocess.run(["say", text])


# -------------------------
# AUDIO RECORDING (VAD)
# -------------------------


def record_audio_vad(
    sample_rate: int = 16000,
    frame_ms: int = 30,
    vad_mode: int = 2,  # 0-3 (3 = most aggressive)
    max_record_seconds: int = 12,
    silence_ms_to_stop: int = 600,
    pre_speech_ms: int = 300,
) -> np.ndarray:
    """
    Records until user stops speaking (voice activity detection).
    Returns float32 mono audio at 16kHz.
    """
    vad = webrtcvad.Vad(vad_mode)

    frame_len = int(sample_rate * frame_ms / 1000)  # samples per frame
    bytes_per_frame = frame_len * 2  # int16 mono

    ring_max = max(1, pre_speech_ms // frame_ms)
    ring = collections.deque(maxlen=ring_max)

    silence_frames_to_stop = max(1, silence_ms_to_stop // frame_ms)
    max_frames = int(max_record_seconds * 1000 / frame_ms)

    voiced = False
    silence_run = 0
    frames_int16 = []

    print("\n🎙️ Start speaking… (auto-stops when you pause)")

    with sd.RawInputStream(
        samplerate=sample_rate,
        blocksize=frame_len,
        dtype="int16",
        channels=1,
    ) as stream:
        for _ in range(max_frames):
            frame_bytes, _overflowed = stream.read(frame_len)
            if len(frame_bytes) < bytes_per_frame:
                continue

            is_speech = vad.is_speech(frame_bytes, sample_rate)

            if not voiced:
                ring.append(frame_bytes)
                if is_speech:
                    voiced = True
                    frames_int16.extend(list(ring))
                    ring.clear()
            else:
                frames_int16.append(frame_bytes)
                if is_speech:
                    silence_run = 0
                else:
                    silence_run += 1
                    if silence_run >= silence_frames_to_stop:
                        break

    if not frames_int16:
        print("🤷 No speech detected.")
        return np.array([], dtype=np.float32)

    audio_int16 = np.frombuffer(b"".join(frames_int16), dtype=np.int16)
    audio_f32 = audio_int16.astype(np.float32) / 32768.0
    print("✅ Captured utterance.")
    return audio_f32


# -------------------------
# SPEECH TO TEXT
# -------------------------


def transcribe(whisper: WhisperModel, audio: np.ndarray) -> str:
    segments, _info = whisper.transcribe(
        audio,
        language=LANGUAGE,
        vad_filter=True,
        beam_size=1,
        best_of=1,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


# -------------------------
# LLM RESPONSE (STREAMING)
# -------------------------


def reply_llm_stream(user_text: str):
    if not user_text:
        yield "Sorry, I didn't catch that."
        return

    stream = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        stream=True,
    )

    for chunk in stream:
        yield chunk["message"]["content"]


# -------------------------
# MAIN LOOP
# -------------------------


def main() -> None:
    print("\nLocal Voice Agent")
    print("-------------------------")
    print(f"Whisper model: {WHISPER_MODEL}")
    print(f"Ollama model:  {OLLAMA_MODEL}")
    print("-------------------------")
    print("Press Enter to talk (Ctrl+C to quit)")

    whisper = WhisperModel(
        WHISPER_MODEL,
        device="auto",
        compute_type="int8",
    )

    while True:
        input("\n➡️ Press Enter to record...")

        audio = record_audio_vad()
        if audio.size == 0:
            speak("Sorry, I didn't catch that.")
            continue

        # STT
        start = time.time()
        transcript = transcribe(whisper, audio)
        print(f"📝 Transcript ({time.time() - start:.2f}s): {transcript}")

        # Streaming LLM -> print tokens + speak in chunks
        print("🤖 Reply: ", end="", flush=True)
        buf = ""
        start = time.time()

        for piece in reply_llm_stream(transcript):
            print(piece, end="", flush=True)
            buf += piece

            # Speak when we hit a natural boundary (sentence-ish)
            if any(p in buf for p in [".", "!", "?", "\n"]) and buf.strip():
                speak(buf.strip())
                buf = ""

        # Speak anything left over
        if buf.strip():
            speak(buf.strip())

        print(f"\n(LLM stream time: {time.time() - start:.2f}s)")


if __name__ == "__main__":
    main()