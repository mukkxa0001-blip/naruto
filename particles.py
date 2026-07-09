"""
particles.py
-------------
A small, dependency-free particle engine used by every jutsu effect
(Rasengan sparks, Chidori electricity, fireball embers, chakra aura waves).
Particles are simple physics points drawn additively so they glow when
blended with the bloom pass in effects.py.
"""

import math
import random

import cv2
import numpy as np


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "size", "color")

    def __init__(self, x, y, vx, vy, life, size, color):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.size = size
        self.color = color  # BGR tuple

    def update(self, dt: float, gravity: float = 0.0, drag: float = 0.98):
        self.vy += gravity * dt
        self.vx *= drag
        self.vy *= drag
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt
        return self.life > 0

    def alpha(self) -> float:
        """Fade out ratio between 0 and 1 based on remaining life."""
        return max(0.0, self.life / self.max_life)


class ParticleSystem:
    """Owns a list of Particle objects and knows how to spawn/update/draw them."""

    def __init__(self, max_particles: int = 600):
        self.particles = []
        self.max_particles = max_particles

    # ---- spawners -------------------------------------------------------

    def spawn_orbit(self, cx, cy, radius, count, color, speed=2.5, size=3):
        """Particles orbiting a center point - used for Rasengan energy ring."""
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            angle = random.uniform(0, 2 * math.pi)
            x = cx + math.cos(angle) * radius
            y = cy + math.sin(angle) * radius
            vx = -math.sin(angle) * speed * random.uniform(0.6, 1.4)
            vy = math.cos(angle) * speed * random.uniform(0.6, 1.4)
            self.particles.append(Particle(x, y, vx, vy, life=0.6, size=size, color=color))

    def spawn_burst(self, cx, cy, count, color, speed_range=(2, 8), size=3, life=0.8):
        """Radial explosion of particles - used for launches and fireball puffs."""
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            angle = random.uniform(0, 2 * math.pi)
            spd = random.uniform(*speed_range)
            vx = math.cos(angle) * spd
            vy = math.sin(angle) * spd
            self.particles.append(Particle(cx, cy, vx, vy, life=life, size=size, color=color))

    def spawn_lightning_jitter(self, cx, cy, count, color, spread=40, size=2):
        """Fast, short-lived sparks for Chidori."""
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            x = cx + random.uniform(-spread, spread)
            y = cy + random.uniform(-spread, spread)
            vx = random.uniform(-6, 6)
            vy = random.uniform(-6, 6)
            self.particles.append(Particle(x, y, vx, vy, life=0.25, size=size, color=color))

    def spawn_flame(self, cx, cy, dir_vec, count, color, size=4):
        """Directional fire/smoke particles for the Fireball Jutsu."""
        dx, dy = dir_vec
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            spread_x = random.uniform(-0.4, 0.4)
            spread_y = random.uniform(-0.4, 0.4)
            vx = (dx + spread_x) * random.uniform(4, 9)
            vy = (dy + spread_y) * random.uniform(4, 9)
            self.particles.append(Particle(cx, cy, vx, vy, life=0.5, size=size, color=color))

    def spawn_aura_wave(self, cx, cy, radius, count, color, size=3):
        """Slow rising particles used for the Chakra Mode aura."""
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            angle = random.uniform(0, 2 * math.pi)
            x = cx + math.cos(angle) * radius
            y = cy + math.sin(angle) * radius
            self.particles.append(Particle(x, y, vx=random.uniform(-0.3, 0.3),
                                            vy=-random.uniform(1.0, 2.2),
                                            life=1.2, size=size, color=color))

    # ---- update / draw ---------------------------------------------------

    def update(self, dt: float, gravity: float = 0.0):
        self.particles = [p for p in self.particles if p.update(dt, gravity=gravity)]

    def draw(self, layer: np.ndarray):
        """
        Draws all particles onto `layer` (a float32 additive-blend canvas,
        same size as the frame) so effects.py can glow/bloom it afterwards.
        """
        for p in self.particles:
            a = p.alpha()
            if a <= 0:
                continue
            color = tuple(int(c * a) for c in p.color)
            cv2.circle(layer, (int(p.x), int(p.y)), max(1, int(p.size * a + 1)),
                       color, -1, cv2.LINE_AA)

    def clear(self):
        self.particles.clear()

    def __len__(self):
        return len(self.particles)