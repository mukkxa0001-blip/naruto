"""
hand_tracking.py
-----------------
Wraps MediaPipe Hands to detect up to two hands from a webcam frame,
extract all 21 landmarks per hand, and apply exponential-moving-average
smoothing so the points do not jitter frame to frame.
"""

import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np


class SmoothedLandmark:
    """Keeps an exponential moving average for a single (x, y, z) point."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.value = None  # np.array([x, y, z])

    def update(self, new_value: np.ndarray) -> np.ndarray:
        if self.value is None:
            self.value = new_value.astype(np.float32)
        else:
            self.value = self.alpha * new_value + (1.0 - self.alpha) * self.value
        return self.value


class HandData:
    """Holds processed data for a single tracked hand."""

    def __init__(self, handedness: str):
        self.handedness = handedness          # "Left" or "Right"
        self.landmarks_px = []                 # list of (x, y) pixel coords, 21 entries
        self.landmarks_norm = []               # list of (x, y, z) normalized coords
        self.center = (0, 0)                   # palm center in pixels
        self.wrist = (0, 0)
        self.last_seen = time.time()


class HandTracker:
    """
    High level wrapper around mediapipe.solutions.hands.

    Usage:
        tracker = HandTracker()
        hands = tracker.process(frame_bgr)
        for hand in hands:
            ... hand.landmarks_px ...
        tracker.draw(frame_bgr, hands)
    """

    NUM_LANDMARKS = 21

    def __init__(self, max_hands: int = 2, detection_conf: float = 0.6,
                 tracking_conf: float = 0.6, smoothing_alpha: float = 0.45,
                 model_complexity: int = 0):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
            model_complexity=model_complexity,  # 0 = fast/lite model, 1 = more accurate but slower
        )

        # Smoothing state is kept per "slot" (0 = first detected hand, 1 = second)
        # rather than per handedness, so a hand that briefly disappears keeps
        # a stable filter when it reappears in the same slot.
        self._smoothers = {
            0: [SmoothedLandmark(smoothing_alpha) for _ in range(self.NUM_LANDMARKS)],
            1: [SmoothedLandmark(smoothing_alpha) for _ in range(self.NUM_LANDMARKS)],
        }

        # Small history buffer per slot, useful for gesture velocity checks.
        self.history = {0: deque(maxlen=15), 1: deque(maxlen=15)}

    def process(self, frame_bgr: np.ndarray):
        """
        Runs detection on a BGR frame and returns a list of HandData objects
        (already smoothed) with pixel-space landmark coordinates.
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.hands.process(frame_rgb)

        hands_out = []
        if not results.multi_hand_landmarks:
            return hands_out

        for slot, (hand_landmarks, handedness_info) in enumerate(
            zip(results.multi_hand_landmarks, results.multi_handedness)
        ):
            if slot > 1:
                break  # only support two hands / two smoothing slots

            label = handedness_info.classification[0].label  # "Left" / "Right"
            hd = HandData(label)

            smoothers = self._smoothers[slot]
            pts_px = []
            pts_norm = []
            for i, lm in enumerate(hand_landmarks.landmark):
                raw = np.array([lm.x * w, lm.y * h, lm.z * w], dtype=np.float32)
                smoothed = smoothers[i].update(raw)
                pts_px.append((int(smoothed[0]), int(smoothed[1])))
                pts_norm.append((smoothed[0] / w, smoothed[1] / h, smoothed[2] / w))

            hd.landmarks_px = pts_px
            hd.landmarks_norm = pts_norm
            hd.wrist = pts_px[0]

            # Palm center approximated as the mean of wrist + 3 knuckle bases.
            base_ids = [0, 5, 9, 13, 17]
            cx = int(np.mean([pts_px[i][0] for i in base_ids]))
            cy = int(np.mean([pts_px[i][1] for i in base_ids]))
            hd.center = (cx, cy)

            self.history[slot].append(hd.center)
            hands_out.append(hd)

        return hands_out

    def draw(self, frame_bgr: np.ndarray, hands, draw_skeleton: bool = True):
        """Optionally draws the 21-point skeleton for debugging / style."""
        if not draw_skeleton:
            return
        connections = self.mp_hands.HAND_CONNECTIONS
        for hd in hands:
            pts = hd.landmarks_px
            for a, b in connections:
                cv2.line(frame_bgr, pts[a], pts[b], (80, 220, 255), 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame_bgr, p, 3, (255, 255, 255), -1, cv2.LINE_AA)

    def close(self):
        self.hands.close()