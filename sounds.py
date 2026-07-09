"""
sounds.py
----------
Generates every sound effect procedurally with NumPy (no external audio
files needed, so the project runs immediately after `pip install`).
Playback is handled by pygame's mixer + sndarray module.
"""

import numpy as np
import pygame


SAMPLE_RATE = 44100


def _to_pygame_sound(wave: np.ndarray) -> pygame.mixer.Sound:
    """Converts a float32 mono array in [-1, 1] into a stereo pygame Sound."""
    wave = np.clip(wave, -1.0, 1.0)
    pcm = (wave * 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])
    stereo = np.ascontiguousarray(stereo)
    return pygame.sndarray.make_sound(stereo)


def _envelope(n_samples: int, attack=0.05, release=0.3) -> np.ndarray:
    """Simple attack/release amplitude envelope to avoid clicks."""
    env = np.ones(n_samples, dtype=np.float32)
    a = int(n_samples * attack)
    r = int(n_samples * release)
    if a > 0:
        env[:a] = np.linspace(0, 1, a)
    if r > 0:
        env[-r:] = np.linspace(1, 0, r)
    return env


def make_charging_tone(duration=1.5, base_freq=180, sweep_to=520) -> np.ndarray:
    """Rising energy hum - used while charging Rasengan."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    freq = np.linspace(base_freq, sweep_to, t.size)
    wave = 0.5 * np.sin(2 * np.pi * freq * t)
    wave += 0.15 * np.sin(2 * np.pi * freq * 2.01 * t)  # slight overtone shimmer
    wave *= _envelope(t.size, attack=0.1, release=0.2)
    return wave.astype(np.float32)


def make_launch_whoosh(duration=0.6) -> np.ndarray:
    """Quick descending whoosh - used when the Rasengan is thrown."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    freq = np.linspace(900, 120, t.size)
    noise = np.random.uniform(-1, 1, t.size) * 0.3
    wave = 0.6 * np.sin(2 * np.pi * freq * t) + noise
    wave *= _envelope(t.size, attack=0.02, release=0.6)
    return wave.astype(np.float32)


def make_lightning_crackle(duration=1.0) -> np.ndarray:
    """Electric crackle noise - used for Chidori."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    noise = np.random.uniform(-1, 1, t.size)
    # High-pass-ish shaping by differencing to emphasize crackle transients
    crackle = np.diff(noise, prepend=noise[0])
    buzz = 0.3 * np.sin(2 * np.pi * 60 * t)
    wave = 0.7 * crackle + buzz
    wave *= _envelope(t.size, attack=0.01, release=0.4)
    return wave.astype(np.float32)


def make_fire_whoosh(duration=1.0) -> np.ndarray:
    """Low rumbling whoosh with noise - used for the Fireball Jutsu."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    noise = np.random.uniform(-1, 1, t.size)
    low = 0.5 * np.sin(2 * np.pi * np.linspace(90, 40, t.size) * t)
    wave = 0.5 * noise + low
    wave *= _envelope(t.size, attack=0.05, release=0.5)
    return wave.astype(np.float32)


def make_aura_hum(duration=2.0) -> np.ndarray:
    """Steady warm hum - used for Chakra Mode / Susanoo ambience."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    wave = 0.35 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 220 * t)
    wave *= _envelope(t.size, attack=0.3, release=0.3)
    return wave.astype(np.float32)


def make_sharingan_ping(duration=0.4) -> np.ndarray:
    """Short sharp ping - used when the Sharingan activates."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    freq = np.linspace(1200, 700, t.size)
    wave = 0.6 * np.sin(2 * np.pi * freq * t)
    wave *= _envelope(t.size, attack=0.02, release=0.7)
    return wave.astype(np.float32)


class SoundManager:
    """
    Owns every pre-generated Sound object and exposes simple play_x() /
    stop_x() helpers so gestures.py / effects.py never touch pygame directly.
    Loop-avoidance flags stop the same one-shot sound from re-triggering
    every single frame while a gesture is held.
    """

    def __init__(self):
        pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=2)
        pygame.mixer.init()

        self.charging = _to_pygame_sound(make_charging_tone())
        self.launch = _to_pygame_sound(make_launch_whoosh())
        self.lightning = _to_pygame_sound(make_lightning_crackle())
        self.fire = _to_pygame_sound(make_fire_whoosh())
        self.aura = _to_pygame_sound(make_aura_hum())
        self.ping = _to_pygame_sound(make_sharingan_ping())

        self._playing_flags = {
            "charging": False,
            "lightning": False,
            "fire": False,
            "aura": False,
        }

    def play_charging(self, active: bool):
        if active and not self._playing_flags["charging"]:
            self.charging.play(loops=-1)
            self._playing_flags["charging"] = True
        elif not active and self._playing_flags["charging"]:
            self.charging.stop()
            self._playing_flags["charging"] = False

    def play_launch_once(self):
        self.launch.play()

    def play_lightning(self, active: bool):
        if active and not self._playing_flags["lightning"]:
            self.lightning.play(loops=-1)
            self._playing_flags["lightning"] = True
        elif not active and self._playing_flags["lightning"]:
            self.lightning.stop()
            self._playing_flags["lightning"] = False

    def play_fire(self, active: bool):
        if active and not self._playing_flags["fire"]:
            self.fire.play(loops=-1)
            self._playing_flags["fire"] = True
        elif not active and self._playing_flags["fire"]:
            self.fire.stop()
            self._playing_flags["fire"] = False

    def play_aura(self, active: bool):
        if active and not self._playing_flags["aura"]:
            self.aura.play(loops=-1)
            self._playing_flags["aura"] = True
        elif not active and self._playing_flags["aura"]:
            self.aura.stop()
            self._playing_flags["aura"] = False

    def play_ping_once(self):
        self.ping.play()

    def stop_all(self):
        pygame.mixer.stop()
        for key in self._playing_flags:
            self._playing_flags[key] = False