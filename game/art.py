"""How the rocket is drawn: a cartoon booster. Only reads the rocket's state; never changes it."""

import math

import pygame

from game.effects import blend
from sim.physics import ROCKET_WIDTH, ROCKET_HEIGHT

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

# Where each leg's brace attaches to the body, measured up from its bottom edge (drawing
# only; the leg's own hinge comes from physics.py). Stowed, the brace folds along the body.
LEG_BRACE_HEIGHT = 2.4       # m
HINGE_RADIUS = 0.22          # The round hinge joint drawn where each leg attaches, m.
PAD_HALF_WIDTH = 0.4         # Half the width of a fully unfolded foot pad, m.
BREAK_POINT = 0.55           # A broken leg snaps this far along it, from the hinge (0 to 1).

# The engine bell hangs from the middle of the body's bottom edge (drawing only), m.
BELL_LENGTH = 0.75
BELL_TOP_HALF_WIDTH = 0.22
BELL_EXIT_HALF_WIDTH = 0.4

# Heights on the body, measured from its center like the physics (+5 m = top), m.
TOP = ROCKET_HEIGHT / 2
BOTTOM = -ROCKET_HEIGHT / 2
INTERSTAGE_BOTTOM = TOP - 1.1              # The dark band at the very top...
BAND_LOW, BAND_HIGH = TOP - 2.45, TOP - 2.2    # ...and a thin dark ring below it.
FIN_LOW, FIN_HIGH = TOP - 0.8, TOP - 0.35  # Grid fins: small stubs on the interstage.
FIN_REACH = 0.32                           # How far each grid fin sticks out from the side.
ENGINE_SECTION_TOP = BOTTOM + 0.9          # The dark engine section at the bottom...
ENGINE_SECTION_FLARE = 0.06                # ...sticks out this far past each side (drawing only).
# The ragged top edges of the soot, left to right: (fraction across the body, from -1 at
# the left side to +1 at the right; height in m). Fractions keep them fitting any width.
SOOT_EDGE = [(-1.0, -3.5), (-0.6, -3.2), (-0.2, -3.6), (0.3, -3.3), (0.7, -3.7), (1.0, -3.4)]
LIGHT_SOOT_EDGE = [(-1.0, -2.0), (-0.5, -1.7), (0.0, -2.1), (0.5, -1.8), (1.0, -2.2)]

# The name painted down the side, read from bottom to top.
MISSION_NAME = "RL-01"
NAME_COLOR = (34, 37, 41)
NAME_CENTER = 1.0            # Height of the name's middle on the body, m.
NAME_SIZE = 0.75             # Font size in m, so the letters grow and shrink with the zoom.
NAME_FONT_PIXELS = 64        # The name is drawn once this big, then scaled down each frame.
_name_image = None           # That drawing, kept so it's made only once.


def draw_rocket(screen, camera, rocket):
    """Draw the flame, engine bell, body and legs, back to front."""
    def to_screen(local_x, local_y):
        """A point on the rocket (meters from its center, upright) -> a pixel position."""
        return camera.to_screen(rocket.to_world(local_x, local_y))

    def shape(points, color):
        """Fill a polygon given in the rocket's own coordinates, so it tilts with the rocket."""
        pygame.draw.polygon(screen, color, [to_screen(x, y) for x, y in points])

    def band(low, high, half_width, color):
        """Fill the strip of the body between two heights: a rectangle, tilted with the rocket."""
        shape([(-half_width, low), (-half_width, high), (half_width, high), (half_width, low)], color)

    def width(meters):
        """A line thickness in pixels that grows with the zoom, but never under 1."""
        return max(1, round(meters * camera.scale))

    # Nothing of the rocket is drawn below the ground: a wreck's bell or a corner pressed into
    # it stays hidden. set_clip limits all drawing to a rectangle until it's reset. The few
    # extra pixels let foot pads resting on the ground show their full thickness.
    old_clip = screen.get_clip()
    ground_row = round(camera.to_screen_y(0))
    screen.set_clip(pygame.Rect(0, 0, screen.get_width(), ground_row + width(0.13)))

    _draw_engine(screen, camera, rocket)

    if rocket.exploded():
        hull = CHARRED_COLOR
    elif rocket.status == "crashed":
        hull = SCORCHED_COLOR
    else:
        hull = BODY_COLOR
    w = ROCKET_WIDTH / 2

    # Grid fins first, so the interstage covers their inner edge. Each is a dark stub with
    # two light slats, like the lattice seen edge-on.
    for side in (-1, 1):
        inner, outer = side * w, side * (w + FIN_REACH)
        shape([(inner, FIN_LOW), (outer, FIN_LOW), (outer, FIN_HIGH), (inner, FIN_HIGH)], DARK_COLOR)
        for i in (1, 2):
            x = inner + (outer - inner) * i / 3
            pygame.draw.line(screen, hull, to_screen(x, FIN_LOW + 0.08), to_screen(x, FIN_HIGH - 0.08),
                             width(0.05))

    # The hull, a shading strip down its right side so it looks round, and the soot.
    band(BOTTOM, TOP, w, hull)
    shape([(0.45 * w, BOTTOM), (0.45 * w, TOP), (0.85 * w, TOP), (0.85 * w, BOTTOM)],
          blend(hull, (0, 0, 0), 0.1))
    light_soot = [(f * w, y) for f, y in LIGHT_SOOT_EDGE]     # Fractions -> meters.
    soot = [(f * w, y) for f, y in SOOT_EDGE]
    shape([(-w, BOTTOM)] + light_soot + [(w, BOTTOM)], blend(hull, LIGHT_SOOT_COLOR, 0.8))
    shape([(-w, BOTTOM)] + soot + [(w, BOTTOM)], blend(hull, SOOT_COLOR, 0.8))

    # Dark parts: interstage, the ring below it, and the slightly wider engine section.
    band(INTERSTAGE_BOTTOM, TOP, w, DARK_COLOR)
    band(BAND_LOW, BAND_HIGH, w, DARK_COLOR)
    band(BOTTOM, ENGINE_SECTION_TOP, w + ENGINE_SECTION_FLARE, DARK_COLOR)

    _draw_name(screen, camera, rocket)

    # A thin outline gives the cartoon edge (the engine section has its own dark edge).
    outline = [to_screen(x, y) for x, y in ((-w, ENGINE_SECTION_TOP), (-w, TOP),
                                             (w, TOP), (w, ENGINE_SECTION_TOP))]
    pygame.draw.polygon(screen, OUTLINE_COLOR, outline, width(0.05))

    # Legs last: they are mounted on the outside of the hull, so stowed they lie over its edge.
    _draw_legs(screen, camera, rocket, width, hull)
    screen.set_clip(old_clip)                    # Back to drawing anywhere.


def _draw_name(screen, camera, rocket):
    """MISSION_NAME down the side: text drawn flat, then turned to stand along the body."""
    global _name_image
    size = NAME_SIZE * camera.scale                # Font size for this zoom, pixels.
    if size < 8:
        return                                     # Too small to read when zoomed far out.
    if _name_image is None:
        # Keep the finished image, not the font: an image stays valid even if pygame is
        # shut down and started again, but a font would crash the program.
        font = pygame.font.SysFont("consolas", NAME_FONT_PIXELS, bold=True)
        _name_image = font.render(MISSION_NAME, True, NAME_COLOR)
    ratio = size / NAME_FONT_PIXELS
    text = pygame.transform.smoothscale(
        _name_image, (round(_name_image.get_width() * ratio), round(_name_image.get_height() * ratio)))
    # pygame turns counterclockwise in degrees. +90 stands the text up, reading bottom to
    # top; the rocket's angle is clockwise, so it is subtracted to lean the text with it.
    text = pygame.transform.rotate(text, 90 - math.degrees(rocket.angle))
    center = camera.to_screen(rocket.to_world(0, NAME_CENTER))
    screen.blit(text, text.get_rect(center=center))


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


def _draw_legs(screen, camera, rocket, width, hull):
    """Each leg: brace, strut, foot pad and hinge. Stowed they fold flat along the hull."""
    strut = width(0.25)
    across = (math.cos(rocket.angle), -math.sin(rocket.angle))   # The rocket's "right", world.
    # The pads fold away while stowed and unfold as the legs open: 0 m wide, then 0.8 m.
    pad_half = PAD_HALF_WIDTH * rocket.leg_deploy
    for side, hinge, foot, touching, broken in zip((-1, 1), rocket.hinges(), rocket.feet(),
                                                   rocket.foot_contacts, rocket.legs_broken):
        brace_top = rocket.to_world(side * ROCKET_WIDTH / 2, BOTTOM + LEG_BRACE_HEIGHT)
        if broken:
            _draw_broken_leg(screen, camera, side, hinge, brace_top, foot, strut)
            _draw_hinge(screen, camera, hinge, hull)
            continue
        # The foot pad: centered on the foot, square to the rocket.
        pad_left = (foot[0] - across[0] * pad_half, foot[1] - across[1] * pad_half)
        pad_right = (foot[0] + across[0] * pad_half, foot[1] + across[1] * pad_half)
        # A foot pressed into the ground (a squashed or broken leg) is drawn on the
        # ground instead, so the leg looks compressed rather than stuck through it.
        lift = max(0.0, -foot[1])
        foot = (foot[0], foot[1] + lift)
        pad_left = (pad_left[0], pad_left[1] + lift)
        pad_right = (pad_right[0], pad_right[1] + lift)
        middle = ((hinge[0] + foot[0]) / 2, (hinge[1] + foot[1]) / 2)
        pygame.draw.line(screen, LEG_COLOR, camera.to_screen(brace_top),
                         camera.to_screen(middle), max(1, strut // 2))
        pygame.draw.line(screen, LEG_COLOR, camera.to_screen(hinge), camera.to_screen(foot), strut)
        if pad_half > 0:
            pad_color = CONTACT_COLOR if touching else LEG_COLOR
            pygame.draw.line(screen, pad_color, camera.to_screen(pad_left),
                             camera.to_screen(pad_right), strut)
        _draw_hinge(screen, camera, hinge, hull)


def _draw_hinge(screen, camera, hinge, hull):
    """The hinge on top of a leg: a dark ring with a hull-colored center, like a bolt."""
    center = camera.to_screen(hinge)
    pygame.draw.circle(screen, LEG_COLOR, center, max(2, HINGE_RADIUS * camera.scale))
    pygame.draw.circle(screen, hull, center, max(1, HINGE_RADIUS * 0.4 * camera.scale))


def broken_leg_shape(side, hinge, foot):
    """Where a snapped leg's pieces are, in world meters: (break point, loose end).

    The top piece still hangs from the hinge, pointing where the leg did. The loose piece
    swings from the break point and hangs straight down; if the ground is in the way, it
    lies on the ground instead, pointing outward (to the leg's own side).
    """
    kink = (hinge[0] + (foot[0] - hinge[0]) * BREAK_POINT,
            hinge[1] + (foot[1] - hinge[1]) * BREAK_POINT)
    piece = math.dist(hinge, foot) * (1 - BREAK_POINT)        # The loose piece's length.
    if kink[1] - piece >= 0:
        return kink, (kink[0], kink[1] - piece)              # Hanging free.
    drop = max(0.0, kink[1])                                 # Height of the break point.
    out = math.sqrt(piece ** 2 - drop ** 2)                  # Pythagoras: the rest lies flat.
    return kink, (kink[0] + side * out, 0.0)


def _draw_broken_leg(screen, camera, side, hinge, brace_top, foot, strut):
    """A leg that gave out: snapped in two, with its loose piece and pad on the ground."""
    kink, end = broken_leg_shape(side, hinge, foot)
    pygame.draw.line(screen, LEG_COLOR, camera.to_screen(brace_top), camera.to_screen(kink),
                     max(1, strut // 2))
    pygame.draw.line(screen, LEG_COLOR, camera.to_screen(hinge), camera.to_screen(kink), strut)
    pygame.draw.line(screen, LEG_COLOR, camera.to_screen(kink), camera.to_screen(end), strut)
    # The pad came off flat, and it's never green: a broken leg holds nothing up.
    pad_half = PAD_HALF_WIDTH * 0.75
    pygame.draw.line(screen, LEG_COLOR, camera.to_screen((end[0] - pad_half, end[1])),
                     camera.to_screen((end[0] + pad_half, end[1])), strut)
