"""Visual effects. They use randomness, so they must never affect the physics."""

import math
import random

import pygame

FIRE_COLORS = [(255, 250, 220), (255, 210, 80), (250, 130, 30), (150, 40, 20)]  # Young -> old.
SMOKE_COLOR = (95, 100, 105)
FLASH_COLOR = (255, 245, 200)
FLASH_TIME = 0.15            # How long the bright flash lasts, s.
SMOKE_TIME = 5.0             # How long the wreck keeps smoking after the blast, s.
DRAG = 1.5                   # How quickly particles slow down in the air, per second.


def blend(color_a, color_b, t):
    """Mix two colors: t = 0 gives color_a, t = 1 gives color_b."""
    return tuple(round(a + (b - a) * t) for a, b in zip(color_a, color_b))


def fire_color(age_fraction):
    """Walk along FIRE_COLORS as a fire particle ages from 0 (new) to 1 (dying)."""
    position = min(age_fraction, 0.999) * (len(FIRE_COLORS) - 1)
    i = int(position)
    return blend(FIRE_COLORS[i], FIRE_COLORS[i + 1], position - i)


class Particle:
    """One dot of fire or smoke, in world meters, with a limited life."""

    def __init__(self, kind, x, y, vx, vy, life, size):
        self.kind = kind          # "fire" or "smoke".
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.age = 0.0
        self.life = life          # Seconds until it disappears.
        self.size = size          # Radius, m.


class Explosion:
    """A flash, a burst of fire, and smoke that keeps rising from the wreck."""

    def __init__(self, x, y):
        self.random = random.Random()     # Its own generator: nothing else's randomness changes.
        self.age = 0.0
        self.x, self.y = x, y
        self.particles = []
        for _ in range(120):
            angle = self.random.uniform(0.1, math.pi - 0.1)    # Mostly upward and sideways.
            speed = self.random.uniform(3, 18)
            self.particles.append(Particle(
                "fire", x, y, speed * math.cos(angle), speed * math.sin(angle),
                life=self.random.uniform(0.4, 1.3), size=self.random.uniform(0.3, 0.9)))
        for _ in range(25):
            self._add_smoke(x, y)

    def _add_smoke(self, x, y):
        self.particles.append(Particle(
            "smoke", x + self.random.uniform(-1, 1), y + self.random.uniform(-1, 1),
            self.random.uniform(-1.5, 1.5), self.random.uniform(0.5, 3.0),
            life=self.random.uniform(2.0, 4.0), size=self.random.uniform(0.6, 1.2)))

    def update(self, dt, source):
        """Move every particle, remove old ones, and puff smoke from `source` (x, y) for a while."""
        self.age = self.age + dt
        if self.age < SMOKE_TIME and self.random.random() < 12 * dt:   # About 12 puffs per second.
            self._add_smoke(*source)
        for p in self.particles:
            p.age = p.age + dt
            slow = max(0.0, 1 - DRAG * dt)
            p.vx = p.vx * slow
            p.vy = p.vy * slow
            if p.kind == "fire":
                p.vy = p.vy - 9.81 * dt          # Burning debris falls back down...
            else:
                p.vy = p.vy + 1.0 * dt           # ...while hot smoke rises.
                p.size = p.size + 0.6 * dt       # And spreads out as it goes.
            p.x = p.x + p.vx * dt
            p.y = p.y + p.vy * dt
            if p.y < 0:                          # Bounce weakly off the ground.
                p.y = 0.0
                p.vy = -p.vy * 0.3
        self.particles = [p for p in self.particles if p.age < p.life]

    def draw(self, screen, camera, sky_color):
        """Draw the flash, then smoke, then fire on top, fading each toward the sky color."""
        if self.age < FLASH_TIME:
            radius = (4 + 30 * self.age) * camera.scale
            pygame.draw.circle(screen, FLASH_COLOR, camera.to_screen((self.x, self.y)), radius)
        for kind in ("smoke", "fire"):
            for p in self.particles:
                if p.kind != kind:
                    continue
                fraction = p.age / p.life
                if kind == "fire":
                    color = fire_color(fraction)
                else:
                    color = blend(SMOKE_COLOR, sky_color, fraction)
                radius = max(1, p.size * camera.scale)
                pygame.draw.circle(screen, color, camera.to_screen((p.x, p.y)), radius)
