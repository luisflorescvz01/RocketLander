"""A stage's preview: a small map of where its flights start.

A dozen starts are drawn from the stage, the same way an episode draws one, and shown as
ghost rockets at their place and tilt. An arrow from each one shows where its starting
speed carries it in a couple of seconds. Settings a picture can't show (fuel, gravity, and
any added later, like wind) are listed as text instead.

The map always covers every start the settings allow, at the same scale, so two stages
can be compared by eye. The sampling and the meters-to-pixels mapping are plain functions,
tested without a window.
"""

import math

import numpy as np
import pygame

from fields import FIELDS, FIELDS_BY_NAME
from hud import LABEL_COLOR, VALUE_COLOR
from physics import PAD_WIDTH, PAD_X, ROCKET_HEIGHT, ROCKET_WIDTH, StartSettings
from scene import GRID_COLOR, GROUND_COLOR, PAD_COLOR, PAD_STRIPE_COLOR, SKY_COLOR
from stages import is_range

PREVIEW_STARTS = 12
DRIFT_SECONDS = 2.0          # The arrows show where each start drifts in this time.
PICTURED = {"height", "x", "vx", "vy", "angle"}   # What the map shows; the rest is text.
GHOST_COLOR = (60, 70, 78, 110)          # See-through, so overlapping starts show.
ARROW_COLOR = (240, 140, 40)

# The part of the world the map covers: every allowed start, with room for the rocket. At
# the furthest tilt allowed, its nose leans out by ROCKET_HEIGHT x sin(tilt).
_MOST_TILT = math.radians(max(abs(FIELDS_BY_NAME["angle"].low), FIELDS_BY_NAME["angle"].high))
WORLD_HALF_WIDTH = (max(abs(FIELDS_BY_NAME["x"].low), FIELDS_BY_NAME["x"].high)
                    + ROCKET_HEIGHT * math.sin(_MOST_TILT) + ROCKET_WIDTH + 1)
WORLD_TOP = FIELDS_BY_NAME["height"].high + ROCKET_HEIGHT + 2


def preview_starts(stage, count=PREVIEW_STARTS, seed=0):
    """`count` starts drawn from the stage. The same seed always gives the same ones."""
    rng = np.random.default_rng(seed)
    return [stage.sample(rng) for _ in range(count)]


def text_lines(stage):
    """One line per setting the map can't show, like "Gravity  1.62 to 9.81 m/s²"."""
    lines = []
    for field in FIELDS:
        if field.name in PICTURED:
            continue
        value = stage.values.get(field.name)
        if value is None:
            shown = f"{field.show(getattr(StartSettings(), field.name))} (default)"
        elif is_range(value):
            shown = f"{field.show(value[0])} to {field.show(value[1])}"
        else:
            shown = field.show(value)
        lines.append((field.label, shown))
    return lines


class PreviewMap:
    """Turns world meters into pixels inside a rectangle: the pad's center in the middle
    of the bottom edge, the ground along it, and the same scale both ways."""

    def __init__(self, rect):
        self.rect = pygame.Rect(rect)
        self.scale = min(self.rect.width / (2 * WORLD_HALF_WIDTH),
                         self.rect.height / WORLD_TOP)          # Pixels per meter.

    def to_screen(self, x, y):
        return (self.rect.centerx + (x - PAD_X) * self.scale,
                self.rect.bottom - y * self.scale)

    def draw(self, surface, starts):
        pygame.draw.rect(surface, SKY_COLOR, self.rect)
        for height in range(10, int(WORLD_TOP), 10):            # A line every 10 m.
            _, y = self.to_screen(0, height)
            pygame.draw.line(surface, GRID_COLOR, (self.rect.left, y), (self.rect.right, y))
        ground = pygame.Rect(self.rect.left, self.rect.bottom - 3, self.rect.width, 3)
        pygame.draw.rect(surface, GROUND_COLOR, ground)
        left, _ = self.to_screen(PAD_X - PAD_WIDTH / 2, 0)
        right, _ = self.to_screen(PAD_X + PAD_WIDTH / 2, 0)
        pygame.draw.rect(surface, PAD_COLOR, (left, ground.top - 2, right - left, 4))
        pygame.draw.line(surface, PAD_STRIPE_COLOR, (left + 2, ground.top), (right - 2, ground.top))

        # The ghosts go on a see-through layer, so where many starts overlap it gets darker.
        layer = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        for start in starts:
            self.draw_ghost(layer, start)
        surface.blit(layer, self.rect.topleft)
        for start in starts:
            self.draw_drift(surface, start)

    def ghost_corners(self, start):
        """The rocket's four corners in pixels (relative to the map), at its start tilt.
        The start height is the rocket's lowest point, as in physics.py."""
        tilt = math.radians(start.angle)
        up = (math.sin(tilt), math.cos(tilt))             # Along the body, toward the nose.
        side = (math.cos(tilt), -math.sin(tilt))
        half = ROCKET_WIDTH / 2
        corners = []
        for along, across in ((0, -half), (0, half), (ROCKET_HEIGHT, half),
                              (ROCKET_HEIGHT, -half)):
            x = start.x + along * up[0] + across * side[0]
            y = start.height + along * up[1] + across * side[1]
            px, py = self.to_screen(x, y)
            corners.append((px - self.rect.left, py - self.rect.top))
        return corners

    def draw_ghost(self, layer, start):
        corners = self.ghost_corners(start)
        pygame.draw.polygon(layer, GHOST_COLOR, corners)
        pygame.draw.polygon(layer, GHOST_COLOR, corners, 1)   # A crisp edge even when thin.

    def draw_drift(self, surface, start):
        """An arrow from the rocket's middle to where its speed takes it in DRIFT_SECONDS."""
        middle = (start.x, start.height + ROCKET_HEIGHT / 2)
        end = (middle[0] + start.vx * DRIFT_SECONDS, middle[1] + start.vy * DRIFT_SECONDS)
        a, b = self.to_screen(*middle), self.to_screen(*end)
        if math.dist(a, b) < 2:
            return                                        # Barely moving: no arrow.
        pygame.draw.line(surface, ARROW_COLOR, a, b, 2)
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        for turn in (2.6, -2.6):                          # The two sides of the arrowhead.
            tip = (b[0] + 6 * math.cos(angle + turn), b[1] + 6 * math.sin(angle + turn))
            pygame.draw.line(surface, ARROW_COLOR, b, tip, 2)


def draw_text_lines(surface, fonts, stage, x, y, width):
    """The settings the map can't show, under it. Returns the y below them."""
    for label, shown in text_lines(stage):
        label_image = fonts["label"].render(label, True, LABEL_COLOR)
        value_image = fonts["value"].render(shown, True, VALUE_COLOR)
        surface.blit(label_image, (x, y))
        surface.blit(value_image, value_image.get_rect(topright=(x + width, y + 1)))
        y = y + 24
    return y
