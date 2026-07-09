"""
gestures.py
------------
Turns raw hand landmark data (from hand_tracking.py) into high level
jutsu states: Rasengan, Chidori, Fireball, Shadow Clone, Susanoo,
Chakra Mode and Sharingan.

Each gesture has a "hold" timer: the user must keep the pose steady for
a required number of seconds before the jutsu activates. Progress
(0.0 - 1.0) is exposed so effects.py can animate a charging build-up.
"""

import math
import time


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _is_fist(hand) -> bool:
    """A hand is a fist when all 4 fingertips are close to the palm center."""
    tips = [hand.landmarks_px[i] for i in (8, 12, 16, 20)]
    return all(_dist(t, hand.center) < 55 for t in tips)


def _is_open_palm(hand) -> bool:
    tips = [hand.landmarks_px[i] for i in (8, 12, 16, 20)]
    return all(_dist(t, hand.center) > 70 for t in tips)


def _palm_normal_z(hand) -> float:
    """
    Rough estimate of which way the palm faces using the average z of the
    finger-base landmarks relative to the wrist. Negative z (in MediaPipe's
    convention, closer to camera) roughly means the palm faces the camera.
    """
    base_ids = [5, 9, 13, 17]
    avg_z = sum(hand.landmarks_norm[i][2] for i in base_ids) / len(base_ids)
    wrist_z = hand.landmarks_norm[0][2]
    return avg_z - wrist_z


class GestureState:
    """Tracks the hold-timer and activation flag for one gesture."""

    def __init__(self, required_seconds: float):
        self.required_seconds = required_seconds
        self.hold_start = None
        self.active = False        # True once the hold time has been met
        self.just_activated = False

    def update(self, condition_met: bool):
        now = time.time()
        self.just_activated = False
        if condition_met:
            if self.hold_start is None:
                self.hold_start = now
            elapsed = now - self.hold_start
            if elapsed >= self.required_seconds and not self.active:
                self.active = True
                self.just_activated = True
        else:
            self.hold_start = None
            self.active = False

    @property
    def progress(self) -> float:
        if self.hold_start is None:
            return 0.0
        if self.active:
            return 1.0
        return min(1.0, (time.time() - self.hold_start) / self.required_seconds)


class GestureDetector:
    """
    Call `update(hands, frame_shape)` once per frame, then read the
    `.states` dict for the current progress/active flags of every jutsu.
    """

    def __init__(self):
        self.states = {
            "rasengan_charge": GestureState(required_seconds=3.0),
            "chidori_charge": GestureState(required_seconds=2.0),
            "fireball_charge": GestureState(required_seconds=2.0),
            "shadow_clone": GestureState(required_seconds=0.4),
            "susanoo_charge": GestureState(required_seconds=5.0),
            "chakra_mode": GestureState(required_seconds=1.5),
            "sharingan": GestureState(required_seconds=0.3),
        }
        self.rasengan_launch = False   # one-shot trigger, set for a single frame
        self._prev_hand_center_dist = None

    def update(self, hands, frame_shape):
        h, w = frame_shape[:2]
        self.rasengan_launch = False

        if len(hands) == 0:
            for state in self.states.values():
                state.update(False)
            return

        one_hand = hands[0]
        two_hands = len(hands) == 2

        # ---- Rasengan: two palms facing each other, roughly ball-holding distance
        rasengan_condition = False
        if two_hands:
            h1, h2 = hands[0], hands[1]
            palm_dist = _dist(h1.center, h2.center)
            facing = (_palm_normal_z(h1) * _palm_normal_z(h2)) < 0  # opposite sign z-trend
            rasengan_condition = 60 < palm_dist < 260 and not _is_fist(h1) and not _is_fist(h2)
        self.states["rasengan_charge"].update(rasengan_condition)

        # Launch: once charged, a fast forward push (z decreasing quickly) fires it.
        if self.states["rasengan_charge"].active and two_hands:
            h1, h2 = hands[0], hands[1]
            avg_z = (h1.landmarks_norm[0][2] + h2.landmarks_norm[0][2]) / 2
            if not hasattr(self, "_rasengan_prev_z"):
                self._rasengan_prev_z = avg_z
            if self._rasengan_prev_z - avg_z > 0.03:  # sudden push toward camera
                self.rasengan_launch = True
                self.states["rasengan_charge"].active = False
                self.states["rasengan_charge"].hold_start = None
            self._rasengan_prev_z = avg_z

        # ---- Chidori: single closed fist held steady
        chidori_condition = (not two_hands) and _is_fist(one_hand)
        self.states["chidori_charge"].update(chidori_condition)

        # ---- Fireball: one hand held in front of the mouth (upper-middle area of frame)
        fireball_condition = False
        for hand in hands:
            in_mouth_zone = (
                abs(hand.center[0] - w / 2) < w * 0.22
                and h * 0.30 < hand.center[1] < h * 0.55
            )
            if in_mouth_zone:
                fireball_condition = True
                break
        self.states["fireball_charge"].update(fireball_condition)

        # ---- Shadow Clone: wrists crossed over each other
        shadow_condition = False
        if two_hands:
            h1, h2 = hands[0], hands[1]
            shadow_condition = (
                (h1.handedness == "Left" and h1.wrist[0] < h2.wrist[0])
                or (h1.handedness == "Right" and h1.wrist[0] > h2.wrist[0])
            ) and _dist(h1.wrist, h2.wrist) < w * 0.18
        self.states["shadow_clone"].update(shadow_condition)

        # ---- Susanoo: both hands raised above head (top of frame) for 5s
        susanoo_condition = two_hands and all(hand.center[1] < h * 0.20 for hand in hands)
        self.states["susanoo_charge"].update(susanoo_condition)

        # ---- Chakra Mode: both fists held near the chest area (mid frame)
        chakra_condition = False
        if two_hands:
            chest_zone = all(h * 0.35 < hand.center[1] < h * 0.75 for hand in hands)
            both_fists = all(_is_fist(hand) for hand in hands)
            close_together = _dist(hands[0].center, hands[1].center) < w * 0.35
            chakra_condition = chest_zone and both_fists and close_together
        self.states["chakra_mode"].update(chakra_condition)

        # ---- Sharingan: index + middle fingertip touching the forehead area
        sharingan_condition = False
        for hand in hands:
            idx_tip = hand.landmarks_px[8]
            mid_tip = hand.landmarks_px[12]
            close_together = _dist(idx_tip, mid_tip) < 35
            near_forehead = idx_tip[1] < h * 0.30
            if close_together and near_forehead:
                sharingan_condition = True
                break
        self.states["sharingan"].update(sharingan_condition)

    def get(self, name: str) -> GestureState:
        return self.states[name]