"""How the rocket is drawn. Only reads the rocket's state; never changes it."""

import math

import pygame

from physics import ROCKET_WIDTH, ROCKET_HEIGHT, LEG_SPAN, LEG_DROP

ROCKET_COLOR = (240, 180, 50)
FLAME_COLOR = (255, 120, 30)
NOZZLE_COLOR = (40, 45, 50)
LEG_COLOR = (60, 70, 75)
CONTACT_COLOR = (30, 150, 90)            # A foot pad that is on the ground.
WRECK_COLOR = (110, 60, 50)
CHARRED_COLOR = (55, 45, 42)             # What's left after an explosion.

# Where the legs attach to the body, measured up from its bottom edge (drawing only).
LEG_HIP_HEIGHT = 1.6         # The main strut's top joint, m.
LEG_BRACE_HEIGHT = 0.2       # The brace's top joint, m.


def draw_rocket(screen, camera, rocket):
    """Draw the engine flame and nozzle, the legs, and the body, back to front."""
    # The nozzle and flame start at the bottom center of the rocket and point
    # opposite to the thrust: the exhaust goes one way, the rocket is pushed the other.
    nozzle = rocket.base()
    direction = rocket.angle - rocket.gimbal
    exhaust = (-math.sin(direction), -math.cos(direction))   # Unit vector, world meters.
    across = (exhaust[1], -exhaust[0])                       # Perpendicular to it.

    def along(distance, side=0.0):
        """A point `distance` m down the exhaust from the nozzle, `side` m across."""
        return camera.to_screen((nozzle[0] + exhaust[0] * distance + across[0] * side,
                          nozzle[1] + exhaust[1] * distance + across[1] * side))

    if rocket.throttle > 0 and rocket.fuel > 0 and rocket.status == "flying":
        flame_length = rocket.throttle * 4.0                 # Up to 4 m long.
        pygame.draw.polygon(screen, FLAME_COLOR, [
            along(0, -ROCKET_WIDTH / 3), along(0, ROCKET_WIDTH / 3), along(flame_length)])
    # The nozzle: a short dark line that shows which way the engine is swiveled.
    pygame.draw.line(screen, NOZZLE_COLOR, along(0), along(0.8), 4)

    # The legs, drawn before the body so they seem to attach behind it. Every point is
    # in the rocket's own coordinates, so to_world() tilts the legs along with the body.
    bottom = -ROCKET_HEIGHT / 2
    strut_width = max(2, round(0.25 * camera.scale))
    for side, foot, touching in zip((-1, 1), rocket.feet(), rocket.foot_contacts):
        hip = rocket.to_world(side * ROCKET_WIDTH / 2, bottom + LEG_HIP_HEIGHT)
        brace_top = rocket.to_world(side * ROCKET_WIDTH / 2, bottom + LEG_BRACE_HEIGHT)
        pad_left = rocket.to_world(side * LEG_SPAN - 0.4, bottom - LEG_DROP)
        pad_right = rocket.to_world(side * LEG_SPAN + 0.4, bottom - LEG_DROP)
        # A foot pressed into the ground (a squashed or broken leg) is drawn on the
        # ground instead, so the leg looks compressed rather than stuck through it.
        lift = max(0.0, -foot[1])
        foot = (foot[0], foot[1] + lift)
        pad_left = (pad_left[0], pad_left[1] + lift)
        pad_right = (pad_right[0], pad_right[1] + lift)
        middle = ((hip[0] + foot[0]) / 2, (hip[1] + foot[1]) / 2)
        pygame.draw.line(screen, LEG_COLOR, camera.to_screen(brace_top),
                         camera.to_screen(middle), max(1, strut_width // 2))
        pygame.draw.line(screen, LEG_COLOR, camera.to_screen(hip), camera.to_screen(foot), strut_width)
        pad_color = CONTACT_COLOR if touching else LEG_COLOR
        pygame.draw.line(screen, pad_color, camera.to_screen(pad_left), camera.to_screen(pad_right), strut_width)

    # The body is now a rotated polygon from its four corners.
    if rocket.exploded():
        body_color = CHARRED_COLOR
    elif rocket.status == "crashed":
        body_color = WRECK_COLOR
    else:
        body_color = ROCKET_COLOR
    pygame.draw.polygon(screen, body_color, [camera.to_screen(p) for p in rocket.corners()])
