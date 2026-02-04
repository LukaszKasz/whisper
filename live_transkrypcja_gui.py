import os
import sys
import queue
import threading
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import tkinter as tk
from tkinter import scrolledtext
import pyperclip
import site

# 1. NAPRAWA DLL DLA NVIDIA (CUDA 12) NA WINDOWS
# Szukamy bibliotek zainstalowanych przez pip i dodajemy je do ścieżki DLL
def setup_cuda_dlls():
    # Szukamy w folderach site-packages
    paths = site.getsitepackages()
    for path in paths:
        nvidia_path = os.path.join(path, "nvidia")
        if os.path.exists(nvidia_path):
            # Przeszukujemy podfoldery w poszukiwaniu folderów 'bin' (gdzie są .dll)
            for root, dirs, files in os.walk(nvidia_path):
                if "bin" in dirs:
                    bin_path = os.path.join(root, "bin")
                    if os.path.isdir(bin_path):
                        # Dodajemy do ścieżki wyszukiwania DLL dla Pythona 3.8+
                        try:
                            os.add_dll_directory(bin_path)
                            # Wymuszamy również w PATH dla starszych mechanizmów / niektórych systemów
                            os.environ["PATH"] = bin_path + os.pathsep + os.environ["PATH"]
                            print(f"Załadowano CUDA DLL z: {bin_path}")
                        except Exception:
                            pass

# Wykonujemy przed importem WhisperModel (choć import już był na górze, 
# faster-whisper ładuje silnik ctranslate2 leniwie przy inicjalizacji)
setup_cuda_dlls()

# Wyłączenie ostrzeżenia o symlinkach na Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

SAMPLE_RATE = 16000
CHUNK_SECONDS = 3

class TranscriberApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Antigravity Live Whisper - GPU (Fixed)")
        self.root.geometry("600x550")
        self.root.configure(bg="#1a1a1a")

        # UI Elements
        self.label = tk.Label(root, text="🎙️ Transkrypcja na żywo (GPU MX450)", font=("Segoe UI", 14, "bold"), fg="#4db8ff", bg="#1a1a1a", pady=10)
        self.label.pack()

        self.text_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=60, height=15, font=("Segoe UI", 11), bg="#2d2d2d", fg="#e0e0e0", insertbackground="white", borderwidth=0)
        self.text_area.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)

        self.btn_frame = tk.Frame(root, bg="#1a1a1a")
        self.btn_frame.pack(pady=10)

        self.copy_btn = tk.Button(self.btn_frame, text="📋 Kopiuj tekst", command=self.copy_text, font=("Segoe UI", 10, "bold"), bg="#2e7d32", fg="white", padx=20, borderwidth=0, cursor="hand2")
        self.copy_btn.pack(side=tk.LEFT, padx=5)

        self.clear_btn = tk.Button(self.btn_frame, text="🗑️ Wyczyść", command=self.clear_text, font=("Segoe UI", 10, "bold"), bg="#c62828", fg="white", padx=20, borderwidth=0, cursor="hand2")
        self.clear_btn.pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="🔧 Przygotowywanie bibliotek CUDA...")
        self.status_label = tk.Label(root, textvariable=self.status_var, font=("Segoe UI", 9, "italic"), fg="#888888", bg="#1a1a1a")
        self.status_label.pack(pady=5)

        # Whisper Logic
        self.audio_q = queue.Queue()
        self.running = True
        self.model = None

        # Start loading model in background
        threading.Thread(target=self.load_model, daemon=True).start()
        
        # Shutdown hook
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def load_model(self):
        try:
            self.status_var.set("⏳ Ładowanie modelu AI do GPU...")
            # MX450 wspiera float16
            self.model = WhisperModel("small", device="cuda", compute_type="float16")
            self.status_var.set("✅ Gotowy! Możesz zacząć mówić.")
            self.start_recording()
        except Exception as e:
            error_msg = str(e)
            if "cublas" in error_msg.lower():
                self.status_var.set("❌ Błąd CUDA: Brak bibliotek DLL.")
            else:
                self.status_var.set(f"❌ Błąd: {error_msg}")
            print(f"Błąd ładowania modelu: {e}")

    def callback(self, indata, frames, time, status):
        if self.running:
            self.audio_q.put(indata.copy())

    def start_recording(self):
        threading.Thread(target=self.audio_loop, daemon=True).start()

    def audio_loop(self):
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=self.callback, dtype="float32"):
                while self.running:
                    needed = int(SAMPLE_RATE * CHUNK_SECONDS)
                    collected = 0
                    chunks = []

                    while collected < needed and self.running:
                        try:
                            x = self.audio_q.get(timeout=1)
                            chunks.append(x)
                            collected += len(x)
                        except queue.Empty:
                            pass

                    if not self.running: break
                    if not chunks: continue

                    audio = np.concatenate(chunks, axis=0).reshape(-1)
                    segments, info = self.model.transcribe(audio, language="pl", vad_filter=True)

                    text = "".join(seg.text for seg in segments).strip()
                    if text:
                        self.update_ui(text + " ")
        except Exception as e:
            print(f"Błąd w pętli audio: {e}")

    def update_ui(self, text):
        if self.root.winfo_exists():
            self.text_area.insert(tk.END, text)
            self.text_area.see(tk.END)

    def copy_text(self):
        content = self.text_area.get("1.0", tk.END).strip()
        if content:
            pyperclip.copy(content)
            current_status = self.status_var.get()
            self.status_var.set("✨ Skopiowano do schowka!")
            self.root.after(2000, lambda: self.status_var.set(current_status))

    def clear_text(self):
        self.text_area.delete("1.0", tk.END)

    def on_closing(self):
        self.running = False
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = TranscriberApp(root)
    root.mainloop()
