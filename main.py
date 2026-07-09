"""
main.py
--------
Entry point for the Naruto-style AR jutsu system.

Run with:  python main.py
Quit with: press 'q' in the video window.

Pipeline per frame:
  1. Capture webcam frame, stabilize it.
  2. Detect hands (hand_tracking.py) with smoothing.
  3. Update gesture hold-timers (gestures.py).
  4. Draw every active jutsu onto a float32 glow layer (effects.py),
     spawning/updating particles (particles.py).
  5. Trigger the matching procedural sounds (sounds.py).
  6. Composite: motion blur -> bloom -> HUD (FPS + jutsu labels).
"""

import time

import cv2
import numpy as np

from hand_tracking import HandTracker
from gestures import GestureDetector
from effects import EffectsRenderer, apply_bloom, MotionBlurBuffer, Stabilizer
from sounds import SoundManager


WINDOW_NAME = "Naruto AR Jutsu System"


def draw_hud(frame, fps, active_labels):
    """Draws the FPS counter and a list of currently active jutsu names."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    y = 65
    for label in active_labels:
        cv2.putText(frame, label, (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
        y += 30


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check that a camera is connected "
                            "and not in use by another application.")

    ret, sample_frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read an initial frame from the webcam.")
    h, w = sample_frame.shape[:2]

    tracker = HandTracker(max_hands=2)
    gesture_detector = GestureDetector()
    renderer = EffectsRenderer(w, h)
    sounds = SoundManager()
    stabilizer = Stabilizer()
    motion_blur = MotionBlurBuffer(decay=0.35)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    prev_time = time.time()
    fps_smooth = 30.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror for a natural "looking in a mirror" feel
            frame = stabilizer.stabilize(frame)

            hands = tracker.process(frame)
            gesture_detector.update(hands, frame.shape)

            # A rough "forehead" point for the Sharingan effect: top-center of frame,
            # nudged toward whichever hand is reaching up for it.
            face_hint = (w // 2, int(h * 0.22))
            for hand in hands:
                if hand.landmarks_px[8][1] < h * 0.30:
                    face_hint = (hand.landmarks_px[8][0], hand.landmarks_px[8][1])

            glow_layer = np.zeros_like(frame, dtype=np.float32)

            # ---- Rasengan ----
            rasengan_state = gesture_detector.get("rasengan_charge")
            renderer.draw_rasengan(glow_layer, hands, rasengan_state, gesture_detector.rasengan_launch)
            sounds.play_charging(rasengan_state.hold_start is not None and not gesture_detector.rasengan_launch)
            if gesture_detector.rasengan_launch:
                sounds.play_launch_once()

            # ---- Chidori ----
            chidori_state = gesture_detector.get("chidori_charge")
            renderer.draw_chidori(glow_layer, hands, chidori_state)
            sounds.play_lightning(chidori_state.active)

            # ---- Fireball ----
            fireball_state = gesture_detector.get("fireball_charge")
            renderer.draw_fireball(glow_layer, hands, fireball_state)
            sounds.play_fire(fireball_state.active)

            # ---- Shadow Clone (modifies the base frame directly) ----
            clone_state = gesture_detector.get("shadow_clone")
            frame = renderer.draw_shadow_clone(frame, hands, clone_state)

            # ---- Susanoo ----
            susanoo_state = gesture_detector.get("susanoo_charge")
            renderer.draw_susanoo(glow_layer, hands, susanoo_state)

            # ---- Chakra Mode ----
            chakra_state = gesture_detector.get("chakra_mode")
            renderer.draw_chakra_mode(glow_layer, hands, chakra_state)
            sounds.play_aura(susanoo_state.active or chakra_state.active)

            # ---- Sharingan ----
            sharingan_state = gesture_detector.get("sharingan")
            if sharingan_state.just_activated:
                sounds.play_ping_once()
            renderer.draw_sharingan(glow_layer, hands, sharingan_state, face_hint)

            # Draw the hand skeleton for visual feedback before compositing glow.
            tracker.draw(frame, hands, draw_skeleton=True)

            # ---- Post-processing: bloom + motion blur ----
            frame = apply_bloom(frame, glow_layer, intensity=1.0)
            frame = motion_blur.apply(frame)

            # ---- FPS + HUD ----
            now = time.time()
            instant_fps = 1.0 / max(1e-6, now - prev_time)
            prev_time = now
            fps_smooth = fps_smooth * 0.9 + instant_fps * 0.1

            active_labels = []
            if rasengan_state.hold_start and not rasengan_state.active:
                active_labels.append(f"Rasengan charging {int(rasengan_state.progress * 100)}%")
            if rasengan_state.active:
                active_labels.append("Rasengan READY - push hands forward!")
            if chidori_state.active:
                active_labels.append("Chidori!")
            if fireball_state.active:
                active_labels.append("Fireball Jutsu!")
            if clone_state.active:
                active_labels.append("Shadow Clone Jutsu!")
            if susanoo_state.hold_start and not susanoo_state.active:
                active_labels.append(f"Susanoo charging {int(susanoo_state.progress * 100)}%")
            if susanoo_state.active:
                active_labels.append("Susanoo!")
            if chakra_state.active:
                active_labels.append("Chakra Mode!")
            if sharingan_state.active:
                active_labels.append("Sharingan!")

            draw_hud(frame, fps_smooth, active_labels)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        sounds.stop_all()


if __name__ == "__main__":
    main()