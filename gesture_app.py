"""
gesture_app.py
─────────────────────────────────────────────────────────────────────────────
Real-time gesture-to-communication app using MediaPipe's PRETRAINED model.
No data collection or training required — works immediately!

Supported gestures → everyday communication words:
  Thumb_Up    → YES / Good / Agree / Alright / Nice / Great
  Thumb_Down  → NO / Bad / Disagree / Not good
  Open_Palm   → STOP / Wait / Hello / Hi
  Closed_Fist → STRONG / Power / Hold on
  Victory     → OK / Peace / Perfect / Done
  Pointing_Up → LISTEN / Attention / One moment / Wait
  ILoveYou    → I LOVE YOU / Thank you / Care
  Unknown     → (not recognized)

Usage:
    python gesture_app.py
    python gesture_app.py --camera 1     # if camera 0 doesn't work

Controls:
    Q / ESC  — quit
    C        — clear message history
    S        — save transcript to file
─────────────────────────────────────────────────────────────────────────────
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import argparse
import sys
import time
import textwrap
from collections import deque
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

# ── MediaPipe Tasks import (works on 0.10.13+) ───────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision as mp_vision
    import mediapipe.python.solutions.drawing_utils  as mp_draw
    import mediapipe.python.solutions.drawing_styles as mp_styles
    import mediapipe.python.solutions.hands          as mp_hands_sol
except ImportError as e:
    sys.exit(
        f"MediaPipe import error: {e}\n"
        f"Please run:  pip install mediapipe==0.10.14"
    )

# ─────────────────────────────────────────────────────────────────────────────
# Gesture → Communication mapping
# Each gesture maps to a primary word and a list of alternates shown on screen
# ─────────────────────────────────────────────────────────────────────────────
GESTURE_MAP = {
    "Thumb_Up": {
        "word":       "YES",
        "meaning":    "Yes / Good / Agree / Alright / Nice / Great",
        "color":      (80, 220, 80),     # green
        "emoji_desc": "Thumbs Up",
    },
    "Thumb_Down": {
        "word":       "NO",
        "meaning":    "No / Bad / Disagree / Not good",
        "color":      (60, 60, 220),     # red
        "emoji_desc": "Thumbs Down",
    },
    "Open_Palm": {
        "word":       "STOP / HELLO",
        "meaning":    "Stop / Wait / Hello / Hi / Pause",
        "color":      (220, 160, 0),     # amber
        "emoji_desc": "Open Palm",
    },
    "Closed_Fist": {
        "word":       "STRONG",
        "meaning":    "Strong / Hold on / Power / Courage",
        "color":      (160, 80, 220),    # purple
        "emoji_desc": "Closed Fist",
    },
    "Victory": {
        "word":       "OK / PEACE",
        "meaning":    "OK / Perfect / Done / Peace / Victory",
        "color":      (0, 210, 210),     # cyan
        "emoji_desc": "Victory / Peace",
    },
    "Pointing_Up": {
        "word":       "ATTENTION",
        "meaning":    "Listen / Attention / One moment / Important",
        "color":      (220, 120, 0),     # orange
        "emoji_desc": "Pointing Up",
    },
    "ILoveYou": {
        "word":       "I LOVE YOU",
        "meaning":    "I love you / Thank you / I care",
        "color":      (220, 80, 160),    # pink
        "emoji_desc": "I Love You",
    },
}

MODEL_PATH = Path("gesture_recognizer.task")

# ── Colours ───────────────────────────────────────────────────────────────────
BLACK      = (0,   0,   0)
WHITE      = (255, 255, 255)
DARK_GRAY  = (30,  30,  30)
MID_GRAY   = (80,  80,  80)
LIGHT_GRAY = (160, 160, 160)


# ─────────────────────────────────────────────────────────────────────────────
# Smoothing buffer — avoids flickering between gestures
# ─────────────────────────────────────────────────────────────────────────────
class GestureBuffer:
    def __init__(self, window: int = 15, min_confidence: float = 0.70):
        self.window         = window
        self.min_confidence = min_confidence
        self._history: deque[tuple[str, float]] = deque(maxlen=window)

    def push(self, gesture: str, confidence: float) -> None:
        self._history.append((gesture, confidence))

    def stable(self) -> tuple:
        if not self._history:
            return None, 0.0
        labels = [h[0] for h in self._history]
        confs  = [h[1] for h in self._history]
        modal  = max(set(labels), key=labels.count)
        # Treat Unknown, None string, or empty as no gesture
        if not modal or modal in ("Unknown", "None", "none"):
            return None, 0.0
        modal_confs = [c for l, c in zip(labels, confs) if l == modal]
        mean_conf   = float(np.mean(modal_confs))
        if mean_conf >= self.min_confidence:
            return modal, mean_conf
        return None, mean_conf


# ─────────────────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────────────────
class GestureApp:
    HOLD_SECS  = 1.2   # hold gesture this long to add to conversation
    BLANK_SECS = 0.8   # cooldown after adding

    def __init__(self, camera: int = 0):
        self.camera_index  = camera
        self.buf           = GestureBuffer()
        self.conversation  = []          # list of (timestamp, word, meaning)
        self._hold_start   = None
        self._last_gesture = None
        self._blank_until  = 0.0
        self._recognizer   = None

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        if not MODEL_PATH.exists():
            print(f"\n  Model file not found: {MODEL_PATH}")
            print("  Please run:  python download_model.py\n")
            sys.exit(1)

        base_opts = mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
        opts = mp_vision.GestureRecognizerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._recognizer = mp_vision.GestureRecognizer.create_from_options(opts)
        print("  Model loaded successfully.")

    def _open_camera(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            sys.exit(f"Cannot open camera {self.camera_index}. Try --camera 1")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        print("  Warming up camera...", end=" ", flush=True)
        for _ in range(30):
            cap.read()
        print("ready.")
        return cap

    # ── Inference ─────────────────────────────────────────────────────────────

    def _recognize(self, frame_bgr: np.ndarray) -> tuple[str | None, float, object]:
        """Run MediaPipe gesture recognizer on one frame."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
        try:
            result = self._recognizer.recognize(mp_image)
        except Exception:
            return None, 0.0, None

        if not result.gestures or not result.gestures[0]:
            return None, 0.0, result

        top = result.gestures[0][0]
        name = top.category_name
        # Treat Unknown or empty string as no detection
        if not name or name in ("Unknown", "None"):
            return None, top.score, result
        return name, top.score, result

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _draw_frame(
        self,
        frame: np.ndarray,
        gesture: str | None,
        confidence: float,
        mp_result,
        hold_progress: float,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        out  = frame.copy()

        # Draw hand landmarks if detected
        if mp_result and mp_result.hand_landmarks:
            for hand_landmarks in mp_result.hand_landmarks:
                # Convert normalized landmarks to pixel coords for drawing
                landmark_px = []
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmark_px.append((cx, cy))
                # Draw connections
                connections = [
                    (0,1),(1,2),(2,3),(3,4),
                    (0,5),(5,6),(6,7),(7,8),
                    (0,9),(9,10),(10,11),(11,12),
                    (0,13),(13,14),(14,15),(15,16),
                    (0,17),(17,18),(18,19),(19,20),
                    (5,9),(9,13),(13,17),
                ]
                color = GESTURE_MAP.get(gesture, {}).get("color", (200, 200, 200)) if gesture else (200, 200, 200)
                for a, b in connections:
                    cv2.line(out, landmark_px[a], landmark_px[b], color, 2, cv2.LINE_AA)
                for px, py in landmark_px:
                    cv2.circle(out, (px, py), 5, WHITE, -1)
                    cv2.circle(out, (px, py), 5, color, 1)

        # Top panel background
        cv2.rectangle(out, (0, 0), (w, 110), DARK_GRAY, -1)

        if gesture and gesture in GESTURE_MAP:
            info  = GESTURE_MAP[gesture]
            color = info["color"]
            word  = info["word"]
            meaning = info["meaning"]

            # Large word
            cv2.putText(out, word, (16, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3, cv2.LINE_AA)

            # Meaning
            cv2.putText(out, meaning, (16, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, LIGHT_GRAY, 1, cv2.LINE_AA)

            # Confidence bar
            bar_x, bar_y, bar_w = 16, 92, 200
            cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), MID_GRAY, -1)
            filled = int(bar_w * confidence)
            cv2.rectangle(out, (bar_x, bar_y), (bar_x + filled, bar_y + 8), color, -1)
            cv2.putText(out, f"{confidence*100:.0f}%",
                        (bar_x + bar_w + 8, bar_y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, LIGHT_GRAY, 1, cv2.LINE_AA)

            # Hold progress arc (outer right)
            if hold_progress > 0:
                cx, cy, r = w - 55, 55, 35
                angle = int(360 * hold_progress)
                cv2.ellipse(out, (cx, cy), (r, r), -90, 0, angle, color, 4, cv2.LINE_AA)
                cv2.putText(out, "HOLD", (cx - 18, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        else:
            cv2.putText(out, "Show a hand gesture", (16, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, MID_GRAY, 2, cv2.LINE_AA)

        # Bottom panel — conversation history (last 4 messages)
        panel_h = 120
        cv2.rectangle(out, (0, h - panel_h), (w, h), (20, 20, 20), -1)
        cv2.line(out, (0, h - panel_h), (w, h - panel_h), MID_GRAY, 1)

        recent = self.conversation[-4:]
        for i, (ts, word, _) in enumerate(recent):
            y = h - panel_h + 22 + i * 24
            alpha = 0.5 + 0.5 * (i / max(len(recent) - 1, 1))
            col = tuple(int(c * alpha) for c in WHITE)
            cv2.putText(out, f"[{ts}]  {word}", (12, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

        # Controls hint
        cv2.putText(out, "Q=Quit  C=Clear  S=Save",
                    (w - 220, h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, MID_GRAY, 1, cv2.LINE_AA)

        return out

    # ── Word confirmation logic ───────────────────────────────────────────────

    def _update_conversation(self, gesture: str | None, now: float) -> float:
        """
        Returns hold_progress (0.0–1.0) for the arc indicator.
        Adds a word to conversation when gesture is held long enough.
        """
        if not gesture or gesture not in GESTURE_MAP or now < self._blank_until:
            self._hold_start   = None
            self._last_gesture = None
            return 0.0

        if gesture != self._last_gesture:
            self._hold_start   = now
            self._last_gesture = gesture
            return 0.0

        elapsed  = now - self._hold_start
        progress = min(elapsed / self.HOLD_SECS, 1.0)

        if elapsed >= self.HOLD_SECS:
            info = GESTURE_MAP[gesture]
            ts   = datetime.now().strftime("%H:%M:%S")
            self.conversation.append((ts, info["word"], info["meaning"]))
            print(f"  [{ts}] Confirmed: {info['word']}  ({info['meaning']})")
            self._hold_start   = None
            self._last_gesture = None
            self._blank_until  = now + self.BLANK_SECS

        return progress

    # ── Save transcript ───────────────────────────────────────────────────────

    def _save_transcript(self) -> None:
        if not self.conversation:
            print("  Nothing to save yet.")
            return
        fname = f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(fname, "w") as f:
            f.write("Gesture Communication Transcript\n")
            f.write("=" * 40 + "\n\n")
            for ts, word, meaning in self.conversation:
                f.write(f"[{ts}]  {word}\n        ({meaning})\n\n")
        print(f"  Saved transcript → {fname}")

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        print("\n Gesture Communication App")
        print(" ─────────────────────────────────────")
        print(" Supported gestures:")
        for key, val in GESTURE_MAP.items():
            print(f"   {val['emoji_desc']:18s} → {val['word']}")
        print("\n Loading model...", end=" ", flush=True)
        self._load_model()

        cap = self._open_camera()
        print("\n Running — show a hand gesture to the camera!")
        print(" Hold it steady for ~1 second to confirm a word.\n")

        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            now   = time.time()

            # Recognize
            raw_gesture, confidence, mp_result = self._recognize(frame)

            # Push to smoothing buffer
            if raw_gesture:
                self.buf.push(raw_gesture, confidence)
            else:
                self.buf.push("Unknown", 0.0)

            stable_gesture, stable_conf = self.buf.stable()

            # Update conversation state
            hold_progress = self._update_conversation(stable_gesture, now)

            # Draw
            out = self._draw_frame(frame, stable_gesture, stable_conf,
                                   mp_result, hold_progress)
            cv2.imshow("Gesture Communication  (Q=Quit)", out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                self.conversation.clear()
                print("  Conversation cleared.")
            elif key == ord("s"):
                self._save_transcript()

        cap.release()
        cv2.destroyAllWindows()
        self._recognizer.close()

        print("\n Final conversation:")
        if self.conversation:
            for ts, word, _ in self.conversation:
                print(f"  [{ts}]  {word}")
        else:
            print("  (empty)")
        print()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gesture Communication App")
    p.add_argument("--camera", type=int, default=0,
                   help="Camera index (default 0, try 1 if not working)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    GestureApp(camera=args.camera).run()
