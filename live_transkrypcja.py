import os
import queue
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# Wyłączenie ostrzeżenia o symlinkach na Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

SAMPLE_RATE = 16000
CHUNK_SECONDS = 4  # co ile sekund rozpoznajemy
audio_q = queue.Queue()

def callback(indata, frames, time, status):
    if status:
        print(status)
    audio_q.put(indata.copy())

def main():
    # model: Korzystamy z GPU (CUDA) dla GeForce MX450
    # compute_type="float16" zapewnia najlepszą wydajność na kartach NVIDIA
    model = WhisperModel("small", device="cuda", compute_type="float16")

    print("🎙️ Mów. Co kilka sekund dopiszę tekst. Stop: Ctrl+C\n")

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback, dtype="float32"):
            while True:
                needed = int(SAMPLE_RATE * CHUNK_SECONDS)
                collected = 0
                chunks = []

                while collected < needed:
                    x = audio_q.get()
                    chunks.append(x)
                    collected += len(x)

                audio = np.concatenate(chunks, axis=0).reshape(-1)
                # faster-whisper przyjmuje float32 numpy, 16kHz
                segments, info = model.transcribe(audio, language="pl", vad_filter=True)

                text = "".join(seg.text for seg in segments).strip()
                if text:
                    print(text, flush=True)

    except KeyboardInterrupt:
        print("\n⏹️ Stop.")

if __name__ == "__main__":
    main()
