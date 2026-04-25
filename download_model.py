"""
download_model.py
Downloads the MediaPipe pretrained gesture recognizer model.
Run this once before running the main app.

Usage:
    python download_model.py
"""

import urllib.request
from pathlib import Path

MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
MODEL_PATH = Path("gesture_recognizer.task")


def download():
    if MODEL_PATH.exists():
        print(f"Model already downloaded: {MODEL_PATH}")
        return

    print("Downloading MediaPipe gesture model (~24 MB)...")
    print(f"  URL: {MODEL_URL}")

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(downloaded / total_size * 100, 100)
        bar = int(pct / 2)
        print(f"\r  [{'#' * bar}{' ' * (50 - bar)}] {pct:.1f}%", end="", flush=True)

    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=progress)
    print(f"\nSaved to: {MODEL_PATH}")
    print("Ready! Run:  python gesture_app.py")


if __name__ == "__main__":
    download()
