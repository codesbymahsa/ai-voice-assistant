import os
import time
import tempfile
from pathlib import Path

import sounddevice as sd
import soundfile as sf
import edge_tts

from faster_whisper import WhisperModel
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

SAMPLE_RATE = 16000
MAX_RECORDING_DURATION = 30
VOICE = "en-US-AriaNeural"

SYSTEM_PROMPT = """
You are a helpful voice assistant.
Keep your responses short, natural, and conversational.
"""

whisper = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)

def record_audio(audio_path: Path):
    input("Press Enter to start recording...")

    audio = sd.rec(
        MAX_RECORDING_DURATION * SAMPLE_RATE,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    start_time = time.monotonic()

    input("Recording... Press Enter to stop.")
    sd.stop()

    recording_duration = time.monotonic() - start_time
    recorded_samples = int(recording_duration * SAMPLE_RATE)

    audio = audio[:recorded_samples]
    sf.write(audio_path, audio, SAMPLE_RATE)

def transcribe_audio(audio_path: Path) -> str:
    audio, _ = sf.read(audio_path, dtype="float32")

    segments, _ = whisper.transcribe(
        audio,
        vad_filter=True
    )

    return " ".join(
        segment.text.strip() for segment in segments
    )

def think(message: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message}
    ]

    return model.invoke(messages).text

def speak(text: str, audio_path: Path):
    speech = edge_tts.Communicate(text, VOICE)
    speech.save_sync(str(audio_path))

    audio, sample_rate = sf.read(audio_path)

    sd.play(audio, sample_rate)
    sd.wait()

def main():
    with tempfile.TemporaryDirectory() as temp_dir:
        recording_path = Path(temp_dir) / "recording.wav"
        reply_path = Path(temp_dir) / "reply.mp3"

        record_audio(recording_path)

        transcript = transcribe_audio(recording_path)

        if not transcript.strip():
            print("No speech detected.")
            return

        print(f"\nYou: {transcript}")

        reply = think(transcript)
        print(f"AI: {reply}")

        if reply:
            speak(reply, reply_path)


if __name__ == "__main__":
    main()