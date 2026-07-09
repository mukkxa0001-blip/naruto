"""
effects.py
-----------
All the actual pixel-drawing for each jutsu, plus shared post-processing
(bloom, motion blur, camera stabilization). Effects are drawn onto a
float32 "glow layer" that gets blurred and additively blended on top of
the camera frame, which is what gives everything its glowing look.
"""

import math
import random
import time

import cv2
import numpy as np

from particles import ParticleSystem


# ----------------------------------------------------------------------
# Post-processing helpers
# ----------------------------------------------------------------------

def apply_bloom(frame_bgr: np.ndarray, glow_layer: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    """
    Blurs the bright glow_layer and additively blends it onto frame_bgr,
    producing a soft "bloom" halo around every glowing effect.
    """
    blurred = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=9, sigmaY=9)
    blurred2 = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=21, sigmaY=21)
    combined = (blurred * 0.6 + blurred2 * 0.4) * intensity
    out = frame_bgr.astype(np.float32) + combined
    return np.clip(out, 0, 255).astype(np.uint8)


class MotionBlurBuffer:
    """Keeps a running weighted average of previous frames for a subtle trail effect."""

    def __init__(self, decay: float = 0.55):
        self.decay = decay
        self.buffer = None

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        frame_f = frame_bgr.astype(np.float32)
        if self.buffer is None:
            self.buffer = frame_f
        else:
            self.buffer = self.buffer * self.decay + frame_f * (1 - self.decay)
        return np.clip(self.buffer, 0, 255).astype(np.uint8)


class Stabilizer:
    """
    Very light camera-shake stabilizer: smooths the frame's global translation
    estimated from optical flow of a few corner features, and warps the frame
    back to compensate for hand-held webcam jitter.

    To keep this cheap enough for real-time use, the expensive feature
    detection + optical flow step only runs every `skip_frames + 1` frames;
    the last computed correction is reused on the frames in between.
    """

    def __init__(self, skip_frames: int = 1):
        self.prev_gray = None
        self.smoothed_dx = 0.0
        self.smoothed_dy = 0.0
        self._last_correction = (0.0, 0.0)
        self.skip_frames = skip_frames
        self._frame_counter = 0

    def stabilize(self, frame_bgr: np.ndarray) -> np.ndarray:
        self._frame_counter += 1
        h, w = frame_bgr.shape[:2]

        if self._frame_counter % (self.skip_frames + 1) != 0:
            # Reuse the last correction instead of recomputing optical flow.
            cx, cy = self._last_correction
            if cx == 0.0 and cy == 0.0:
                return frame_bgr
            m = np.float32([[1, 0, cx], [0, 1, cy]])
            return cv2.warpAffine(frame_bgr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self.prev_gray = gray
            return frame_bgr

        pts_prev = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=30,
                                            qualityLevel=0.01, minDistance=25)
        if pts_prev is None or len(pts_prev) < 6:
            self.prev_gray = gray
            return frame_bgr

        pts_next, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts_prev, None)
        if pts_next is None or status is None:
            self.prev_gray = gray
            return frame_bgr

        mask = status.flatten() == 1
        # goodFeaturesToTrack / calcOpticalFlowPyrLK return points shaped
        # (N, 1, 2); reshape to (N, 2) so column indexing (x = col 0, y = col 1)
        # actually refers to x/y instead of the middle singleton dimension.
        good_prev = pts_prev.reshape(-1, 2)[mask]
        good_next = pts_next.reshape(-1, 2)[mask]
        if len(good_prev) < 6:
            self.prev_gray = gray
            return frame_bgr

        dx = np.median(good_next[:, 0] - good_prev[:, 0])
        dy = np.median(good_next[:, 1] - good_prev[:, 1])

        # Smooth the estimated jitter so intentional camera pans are not fought.
        self.smoothed_dx = 0.85 * self.smoothed_dx + 0.15 * dx
        self.smoothed_dy = 0.85 * self.smoothed_dy + 0.15 * dy
        correction_x = self.smoothed_dx - dx
        correction_y = self.smoothed_dy - dy
        self._last_correction = (correction_x, correction_y)

        m = np.float32([[1, 0, correction_x], [0, 1, correction_y]])
        stabilized = cv2.warpAffine(frame_bgr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

        self.prev_gray = gray
        return stabilized


# ----------------------------------------------------------------------
# Main effect renderer
# ----------------------------------------------------------------------

class EffectsRenderer:
    """
    Owns particle systems for every jutsu and knows how to draw each one
    onto the shared glow layer given the current gesture states and hands.
    """

    def __init__(self, frame_w: int, frame_h: int):
        self.w = frame_w
        self.h = frame_h

        self.rasengan_particles = ParticleSystem()
        self.chidori_particles = ParticleSystem()
        self.fire_particles = ParticleSystem()
        self.chakra_particles = ParticleSystem()

        self.rasengan_radius = 0.0
        self.projectiles = []          # flying Rasengan spheres: dict(x,y,vx,vy,radius,life)
        self.clone_alpha = 0.0
        self.susanoo_breath_phase = 0.0
        self._last_time = time.time()

    # -- shared timing -------------------------------------------------

    def _dt(self):
        now = time.time()
        dt = max(1e-3, now - self._last_time)
        self._last_time = now
        return dt

    # -- individual jutsu drawers ---------------------------------------

    def draw_rasengan(self, layer, hands, gstate, launch_triggered: bool):
        if not (gstate.hold_start or gstate.active) or len(hands) < 2:
            self.rasengan_radius *= 0.9  # shrink away smoothly if released
        else:
            cx = int((hands[0].center[0] + hands[1].center[0]) / 2)
            cy = int((hands[0].center[1] + hands[1].center[1]) / 2)
            target_radius = 18 + gstate.progress * 42
            self.rasengan_radius += (target_radius - self.rasengan_radius) * 0.2

            # Core glow sphere - layered circles for a soft blue orb.
            for r_mult, alpha in ((1.0, 1.0), (0.7, 0.8), (0.4, 0.6)):
                r = max(1, int(self.rasengan_radius * r_mult))
                color = (255 * alpha, 200 * alpha, 60 * alpha)  # bright blue-white (BGR)
                cv2.circle(layer, (cx, cy), r, color, -1, cv2.LINE_AA)

            self.rasengan_particles.spawn_orbit(cx, cy, self.rasengan_radius + 6,
                                                 count=4, color=(255, 180, 40))
            self._rasengan_last_pos = (cx, cy)

        if launch_triggered and hasattr(self, "_rasengan_last_pos"):
            cx, cy = self._rasengan_last_pos
            self.projectiles.append({
                "x": float(cx), "y": float(cy),
                "vx": 0.0, "vy": -14.0,   # launches "forward" visualized as upward/away
                "radius": max(20.0, self.rasengan_radius),
                "life": 1.5,
            })
            self.rasengan_particles.spawn_burst(cx, cy, 40, (255, 200, 80), speed_range=(3, 10))
            self.rasengan_radius = 0.0

        dt = self._dt()
        self.rasengan_particles.update(dt)
        self.rasengan_particles.draw(layer)

        # Update flying projectiles independently of hand tracking.
        alive = []
        for proj in self.projectiles:
            proj["x"] += proj["vx"]
            proj["y"] += proj["vy"]
            proj["life"] -= dt
            if proj["life"] > 0:
                cv2.circle(layer, (int(proj["x"]), int(proj["y"])), int(proj["radius"]),
                           (255, 200, 60), -1, cv2.LINE_AA)
                self.rasengan_particles.spawn_orbit(proj["x"], proj["y"], proj["radius"] + 5,
                                                     count=2, color=(255, 180, 40))
                alive.append(proj)
        self.projectiles = alive

    def draw_chidori(self, layer, hands, gstate):
        if not gstate.active or len(hands) == 0:
            return
        hand = hands[0]
        cx, cy = hand.center

        # Jagged lightning bolts radiating from the fist.
        for _ in range(6):
            angle = random.uniform(0, 2 * math.pi)
            length = random.uniform(25, 70)
            points = [(cx, cy)]
            steps = 4
            for i in range(1, steps + 1):
                jitter_angle = angle + random.uniform(-0.5, 0.5)
                px = points[-1][0] + math.cos(jitter_angle) * (length / steps)
                py = points[-1][1] + math.sin(jitter_angle) * (length / steps)
                points.append((int(px), int(py)))
            for a, b in zip(points, points[1:]):
                cv2.line(layer, a, b, (255, 220, 120), 2, cv2.LINE_AA)

        self.chidori_particles.spawn_lightning_jitter(cx, cy, 8, (255, 200, 90))
        dt = self._dt()
        self.chidori_particles.update(dt)
        self.chidori_particles.draw(layer)

    def draw_fireball(self, layer, hands, gstate):
        if not gstate.active or len(hands) == 0:
            return
        hand = hands[0]
        cx, cy = hand.center
        direction = (0, -1)  # visualized as travelling upward/away from the mouth

        if not hasattr(self, "_fire_travel"):
            self._fire_travel = 0.0
        self._fire_travel += 6

        fx, fy = cx, cy - self._fire_travel
        radius = 26 + 6 * math.sin(time.time() * 10)
        for r_mult, color in ((1.0, (30, 90, 255)), (0.6, (30, 160, 255)), (0.3, (60, 220, 255))):
            cv2.circle(layer, (int(fx), int(fy)), int(radius * r_mult), color, -1, cv2.LINE_AA)

        self.fire_particles.spawn_flame(fx, fy, direction, 6, (30, 120, 255))
        dt = self._dt()
        self.fire_particles.update(dt, gravity=-2)
        self.fire_particles.draw(layer)

        if self._fire_travel > 400:
            self._fire_travel = 0.0

    def draw_shadow_clone(self, frame_bgr, person_hands, gstate):
        """
        Draws faded translucent copies of the whole current frame, offset to
        the sides, to imitate the Shadow Clone jutsu without needing a full
        body segmentation model.
        """
        if gstate.hold_start is None and not gstate.active:
            self.clone_alpha *= 0.85
        else:
            self.clone_alpha = min(0.45, self.clone_alpha + 0.05)

        if self.clone_alpha < 0.02:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        out = frame_bgr.copy()
        for offset in (-int(w * 0.28), int(w * 0.28)):
            m = np.float32([[1, 0, offset], [0, 1, 0]])
            shifted = cv2.warpAffine(frame_bgr, m, (w, h), borderMode=cv2.BORDER_CONSTANT)
            out = cv2.addWeighted(out, 1.0, shifted, self.clone_alpha, 0)
        return out

    def draw_susanoo(self, layer, hands, gstate):
        if not gstate.active or len(hands) == 0:
            return
        cx = int(np.mean([hand.center[0] for hand in hands]))
        top_y = min(hand.center[1] for hand in hands)
        base_y = self.h

        self.susanoo_breath_phase += 0.05
        breath = 1.0 + 0.03 * math.sin(self.susanoo_breath_phase)

        body_w = int(self.w * 0.5 * breath)
        body_h = int((base_y - top_y) * breath)
        top_y_b = int(base_y - body_h)

        overlay = np.zeros_like(layer)
        # Torso as a rounded rectangle silhouette.
        cv2.ellipse(overlay, (cx, (top_y_b + base_y) // 2), (body_w // 2, body_h // 2),
                    0, 0, 360, (255, 160, 40), -1, cv2.LINE_AA)
        # Head.
        head_r = int(body_w * 0.22)
        head_cy = top_y_b + head_r
        cv2.circle(overlay, (cx, head_cy), head_r, (255, 160, 40), -1, cv2.LINE_AA)
        # Glowing eyes.
        eye_offset = int(head_r * 0.4)
        eye_r = max(2, int(head_r * 0.12))
        for ex in (cx - eye_offset, cx + eye_offset):
            cv2.circle(overlay, (ex, head_cy), eye_r, (60, 60, 255), -1, cv2.LINE_AA)

        layer += overlay.astype(np.float32) * 0.5

    def draw_chakra_mode(self, layer, hands, gstate):
        if not gstate.active or len(hands) == 0:
            return
        cx = int(np.mean([hand.center[0] for hand in hands]))
        cy = int(np.mean([hand.center[1] for hand in hands])) + 60  # roughly chest/body area

        pulse = 60 + 20 * math.sin(time.time() * 4)
        cv2.circle(layer, (cx, cy), int(pulse), (20, 220, 255), 3, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), int(pulse * 1.4), (20, 200, 255), 2, cv2.LINE_AA)

        self.chakra_particles.spawn_aura_wave(cx, cy, pulse, 5, (20, 220, 255))
        dt = self._dt()
        self.chakra_particles.update(dt, gravity=0.0)
        self.chakra_particles.draw(layer)

    def draw_sharingan(self, layer, hands, gstate, face_hint_point):
        if not gstate.active:
            return
        fx, fy = face_hint_point
        for ex in (fx - 25, fx + 25):
            cv2.circle(layer, (int(ex), int(fy)), 10, (40, 30, 220), -1, cv2.LINE_AA)
            cv2.circle(layer, (int(ex), int(fy)), 14, (40, 30, 220), 2, cv2.LINE_AA)
            # Tomoe-style dots around the pupil for a Sharingan look.
            for k in range(3):
                angle = time.time() * 2 + k * (2 * math.pi / 3)
                dx = ex + math.cos(angle) * 7
                dy = fy + math.sin(angle) * 7
                cv2.circle(layer, (int(dx), int(dy)), 2, (0, 0, 0), -1, cv2.LINE_AA)