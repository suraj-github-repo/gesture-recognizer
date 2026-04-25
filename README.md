# Gesture Communication App
### Talk to mute / hearing-impaired persons using hand gestures
### No training required — works immediately with a pretrained model!

---

## Supported Gestures

| Gesture | Hand Sign | Meaning / Words |
|---------|-----------|-----------------|
| Thumbs Up | 👍 | YES / Good / Agree / Alright / Nice / Great |
| Thumbs Down | 👎 | NO / Bad / Disagree / Not good |
| Open Palm | ✋ | STOP / Wait / Hello / Hi / Pause |
| Closed Fist | ✊ | STRONG / Hold on / Power / Courage |
| Victory (Peace) | ✌️ | OK / Perfect / Done / Peace |
| Pointing Up | ☝️ | ATTENTION / Listen / One moment |
| I Love You | 🤟 | I LOVE YOU / Thank you / I care |

---

## Setup (one time only)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the pretrained model (~24 MB)
python download_model.py
```

---

## Run

```bash
python gesture_app.py

# If camera 0 doesn't work:
python gesture_app.py --camera 1
```

---

## How to Use

1. Open the app — your webcam turns on
2. Show one of the hand gestures above
3. **Hold it steady for ~1 second** — a circular progress indicator fills up
4. The word is confirmed and added to the conversation history at the bottom
5. Lower your hand briefly, then show the next gesture

### Controls
| Key | Action |
|-----|--------|
| Q or ESC | Quit |
| C | Clear conversation history |
| S | Save transcript to a .txt file |

---

## How It Works

- Uses **MediaPipe's pretrained Gesture Recognizer** model (24MB, runs fully offline)
- A **15-frame smoothing buffer** eliminates flickering between gestures
- **1-second hold confirmation** prevents accidental triggers
- No GPU, no cloud API, no training data needed

---

## Common Questions

**Q: Can I add more gestures?**
A: Yes — use the original sign_language_recognition project to train custom signs on top of this.

**Q: Does it work offline?**
A: Yes, after downloading the model once it runs entirely offline.

**Q: What languages / signs does it support?**
A: The 7 gestures above are universal hand signs understood across most cultures and sign languages.
