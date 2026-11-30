"""How the rocket is drawn: a cartoon booster. Only reads the rocket's state; never changes it."""

import math

import pygame

from effects import blend
from physics import ROCKET_WIDTH, ROCKET_HEIGHT, LEG_SPAN, LEG_DROP

BODY_COLOR = (244, 246, 248)             # Clean white hull.
SCORCHED_COLOR = (170, 158, 150)         # The hull after a crash.
CHARRED_COLOR = (55, 45, 42)             # What's left after an explosion.
OUTLINE_COLOR = (70, 76, 82)
DARK_COLOR = (34, 37, 41)                # Interstage, engine skirt and grid fins.
SOOT_COLOR = (105, 102, 98)              # Exhaust stains near the bottom...
LIGHT_SOOT_COLOR = (178, 175, 170)       # ...fading out higher up.
BELL_COLOR = (48, 48, 54)                # The engine's nozzle.
FLAME_COLOR = (255, 130, 35)
FLAME_CORE_COLOR = (255, 225, 130)
LEG_COLOR = (45, 48, 52)                 # Carbon-grey legs.
CONTACT_COLOR = (30, 150, 90)            # A foot pad that is on the ground.

# Where the legs attach to the body, measured up from its bottom edge (drawing only).
LEG_HIP_HEIGHT = 1.6         # The main strut's top joint, m.
LEG_BRACE_HEIGHT = 0.2       # The brace's top joint, m.

# The engine bell hangs from the middle of the body's bottom edge (drawing only), m.
BELL_LENGTH = 0.75
BELL_TOP_HALF_WIDTH = 0.22
BELL_EXIT_HALF_WIDTH = 0.4

# Heights on the body, measured from its center like the physics (+4 m = top), m.
TOP = ROCKET_HEIGHT / 2
BOTTOM = -ROCKET_HEIGHT / 2
INTERSTAGE_BOTTOM = TOP - 1.1
FIN_LOW, FIN_HIGH = TOP - 0.95, TOP - 0.3
FIN_REACH = 0.55             # How far each grid fin sticks out from the side.
# The ragged top edges of the soot, left to right: (fraction across the body, from -1 at
# the left side to +1 at the right; height in m). Fractions keep them fitting any width.
SOOT_EDGE = [(-1.0, -3.5), (-0.6, -3.2), (-0.2, -3.6), (0.3, -3.3), (0.7, -3.7), (1.0, -3.4)]
LIGHT_SOOT_EDGE = [(-1.0, -2.0), (-0.5, -1.7), (0.0, -2.1), (0.5, -1.8), (1.0, -2.2)]


def draw_rocket(screen, camera, rocket):
    """Draw the flame, engine bell, legs and body, back to front."""
    def to_screen(local_x, local_y):
        """A point on the rocket (meters from its center, upright) -> a pixel position."""
        return camera.to_screen(rocket.to_world(local_x, local_y))

    def shape(points, color):
        """Fill a polygon given in the rocket's own coordinates, so it tilts with the rocket."""
        pygame.draw.polygon(screen, color, [to_screen(x, y) for x, y in points])

    def width(meters):
        """A line thickness in pixels that grows with the zoom, but never under 1."""
        return max(1, round(meters * camera.scale))

    _draw_engine(screen, camera, rocket)
    _draw_legs(screen, camera, rocket, width)

    if rocket.exploded():
        hull = CHARRED_COLOR
    elif rocket.status == "crashed":
        hull = SCORCHED_COLOR
    else:
        hull = BODY_COLOR
    w = ROCKET_WIDTH / 2

    # The hull, a shading strip down its right side so it looks round, and the soot.
    shape([(-w, BOTTOM), (-w, TOP), (w, TOP), (w, BOTTOM)], hull)
    shape([(0.45 * w, BOTTOM), (0.45 * w, TOP), (0.85 * w, TOP), (0.85 * w, BOTTOM)],
          blend(hull, (0, 0, 0), 0.1))
    light_soot = [(f * w, y) for f, y in LIGHT_SOOT_EDGE]     # Fractions -> meters.
    soot = [(f * w, y) for f, y in SOOT_EDGE]
    shape([(-w, BOTTOM)] + light_soot + [(w, BOTTOM)], blend(hull, LIGHT_SOOT_COLOR, 0.8))
    shape([(-w, BOTTOM)] + soot + [(w, BOTTOM)], blend(hull, SOOT_COLOR, 0.8))
    shape([(-w, BOTTOM), (-w, BOTTOM + 0.25), (w, BOTTOM + 0.25), (w, BOTTOM)], DARK_COLOR)

    # The interstage: a dark band at the top.
    shape([(-w, INTERSTAGE_BOTTOM), (-w, TOP), (w, TOP), (w, INTERSTAGE_BOTTOM)], DARK_COLOR)

    # Grid fins: a dark frame sticking out on each side, with a lattice inside.
    for side in (-1, 1):
        inner, outer = side * w, side * (w + FIN_REACH)
        frame = [(inner, FIN_LOW), (outer, FIN_LOW), (outer, FIN_HIGH), (inner, FIN_HIGH)]
        pygame.draw.polygon(screen, DARK_COLOR, [to_screen(x, y) for x, y in frame], width(0.07))
        for i in (1, 2):                                   # Two lines across, two lines up.
            x = inner + (outer - inner) * i / 3
            y = FIN_LOW + (FIN_HIGH - FIN_LOW) * i / 3
            pygame.draw.line(screen, DARK_COLOR, to_screen(x, FIN_LOW), to_screen(x, FIN_HIGH), width(0.04))
            pygame.draw.line(screen, DARK_COLOR, to_screen(inner, y), to_screen(outer, y), width(0.04))

    # A thin outline gives the cartoon edge.
    outline = [to_screen(x, y) for x, y in ((-w, BOTTOM), (-w, TOP), (w, TOP), (w, BOTTOM))]
    pygame.draw.polygon(screen, OUTLINE_COLOR, outline, width(0.05))


def _draw_engine(screen, camera, rocket):
    """The flame and the engine bell. Both point along the exhaust, so they swivel together."""
    base = rocket.base()
    direction = rocket.angle - rocket.gimbal
    exhaust = (-math.sin(direction), -math.cos(direction))   # Unit vector, world meters.
    across = (exhaust[1], -exhaust[0])                       # Perpendicular to it.

    def along(distance, side=0.0):
        """A point `distance` m down the exhaust from the base, `side` m across."""
        return camera.to_screen((base[0] + exhaust[0] * distance + across[0] * side,
                                 base[1] + exhaust[1] * distance + across[1] * side))

    if rocket.throttle > 0 and rocket.fuel > 0 and rocket.status == "flying":
        length = rocket.throttle * 4.0                       # Up to 4 m long.
        start = BELL_LENGTH - 0.05                           # Starts just inside the bell's exit.
        pygame.draw.polygon(screen, FLAME_COLOR, [
            along(start, -BELL_EXIT_HALF_WIDTH * 0.85), along(start, BELL_EXIT_HALF_WIDTH * 0.85),
            along(start + length)])
        pygame.draw.polygon(screen, FLAME_CORE_COLOR, [
            along(start, -BELL_EXIT_HALF_WIDTH * 0.45), along(start, BELL_EXIT_HALF_WIDTH * 0.45),
            along(start + length * 0.55)])
    pygame.draw.polygon(screen, BELL_COLOR, [
        along(0, -BELL_TOP_HALF_WIDTH), along(0, BELL_TOP_HALF_WIDTH),
        along(BELL_LENGTH, BELL_EXIT_HALF_WIDTH), along(BELL_LENGTH, -BELL_EXIT_HALF_WIDTH)])


def _draw_legs(screen, camera, rocket, width):
    """The legs, drawn before the body so they seem to attach behind it."""
    strut = width(0.25)
    for side, foot, touching in zip((-1, 1), rocket.feet(), rocket.foot_contacts):
        hip = rocket.to_world(side * ROCKET_WIDTH / 2, BOTTOM + LEG_HIP_HEIGHT)
        brace_top = rocket.to_world(side * ROCKET_WIDTH / 2, BOTTOM + LEG_BRACE_HEIGHT)
        pad_left = rocket.to_world(side * LEG_SPAN - 0.4, BOTTOM - LEG_DROP)
        pad_right = rocket.to_world(side * LEG_SPAN + 0.4, BOTTOM - LEG_DROP)
        # A foot pressed into the ground (a squashed or broken leg) is drawn on the
        # ground instead, so the leg looks compressed rather than stuck through it.
        lift = max(0.0, -foot[1])
        foot = (foot[0], foot[1] + lift)
        pad_left = (pad_left[0], pad_left[1] + lift)
        pad_right = (pad_right[0], pad_right[1] + lift)
        middle = ((hip[0] + foot[0]) / 2, (hip[1] + foot[1]) / 2)
        pygame.draw.line(screen, LEG_COLOR, camera.to_screen(brace_top),
                         camera.to_screen(middle), max(1, strut // 2))
        pygame.draw.line(screen, LEG_COLOR, camera.to_screen(hip), camera.to_screen(foot), strut)
        pad_color = CONTACT_COLOR if touching else LEG_COLOR
        pygame.draw.line(screen, pad_color, camera.to_screen(pad_left), camera.to_screen(pad_right), strut)
