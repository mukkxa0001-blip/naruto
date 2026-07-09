# Naruto AR Jutsu System

Real-time webcam AR effects (Rasengan, Chidori, Fireball Jutsu, Shadow Clone,
Susanoo, Chakra Mode, Sharingan) built with OpenCV + MediaPipe Hands.

## Requirements

- Python 3.12
- A webcam

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python main.py
```

Press **q** in the video window to quit.

## Project structure

| File               | Responsibility                                              |
|--------------------|---------------------------------------------------------------|
| `main.py`          | Webcam loop, ties every module together, HUD, FPS counter    |
| `hand_tracking.py` | MediaPipe Hands wrapper, 21-landmark smoothing                |
| `gestures.py`      | Turns landmarks into jutsu hold-timers / activation states    |
| `particles.py`     | Generic particle engine (orbit, burst, lightning, flame, aura)|
| `effects.py`       | Draws every jutsu visual + bloom / motion blur / stabilization|
| `sounds.py`        | Procedurally generates every sound effect with NumPy + pygame |

## Gestures

1. **Rasengan** - hold both palms facing each other, ball-holding distance, for 3s. Push hands forward quickly to launch it.
2. **Chidori** - make a fist with one hand and hold for 2s.
3. **Fireball Jutsu** - hold one hand in front of your mouth for 2s.
4. **Shadow Clone** - cross your wrists in front of you.
5. **Susanoo** - raise both hands above your head for 5s.
6. **Chakra Mode** - make both fists and hold them near your chest.
7. **Sharingan** - touch your index and middle fingertip together near your forehead.

## Notes

- `mediapipe` is pinned to `0.10.14` in `requirements.txt` on purpose: newer mediapipe releases removed the legacy `mediapipe.solutions.hands` API that `hand_tracking.py` uses in favor of a separate downloadable-model "Tasks" API. Installing exactly this version guarantees the project runs immediately with no extra model downloads.
- All sounds are generated procedurally at startup (sine/noise synthesis), so no external audio assets are required.
- Detection zones (mouth, forehead, chest, above-head) are approximated from frame position since no separate face-mesh model is used; keep your whole upper body in frame for best results.
- If FPS is low, lower the webcam capture resolution in `main.py` (`cv2.CAP_PROP_FRAME_WIDTH/HEIGHT`).