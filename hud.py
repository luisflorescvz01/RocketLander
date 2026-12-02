"""The on-screen information: two panels of flight data, the result, and the controls.

Only reads the rocket's state; never changes it.
"""

import math

import pygame

from fields import signed
from physics import (
    DRY_MASS, START_FUEL, MAX_THRUST, MAX_GIMBAL, PAD_WIDTH,
    SAFE_SPEED, SAFE_ANGLE, SETTLE_SPIN,
)

LANDED_COLOR = (20, 120, 80)
OFF_PAD_COLOR = (170, 110, 20)
CRASHED_COLOR = (180, 50, 40)

# Panel colors. The fourth number is alpha (opacity): 0 = invisible, 255 = solid.
PANEL_COLOR = (250, 252, 253, 215)
PANEL_EDGE_COLOR = (185, 198, 205)
PAUSE_SHADE_COLOR = (20, 30, 35, 80)      # Laid over everything while paused.
HEADER_COLOR = (120, 135, 142)
LABEL_COLOR = (85, 98, 105)
VALUE_COLOR = (30, 40, 45)
TRACK_COLOR = (214, 223, 228)            # The empty part of bars and gauges.
GOOD_COLOR = (25, 140, 90)
WARN_COLOR = (210, 135, 20)
DANGER_COLOR = (195, 55, 45)
THROTTLE_COLOR = (240, 140, 40)
FUEL_COLOR = (60, 130, 190)

# Layout, in pixels.
MARGIN = 12                  # Gap between the window's edge and a panel.
PANEL_WIDTH = 240
PADDING = 10                 # Gap between a panel's edge and what's inside it.
HEADER_HEIGHT = 24
ROW_HEIGHT = 22
BAR_LEFT = 80                # Bars and gauges start this far from the panel's left edge...
BAR_RIGHT = 86               # ...and end this far from its right edge, leaving room for a value.
DIAL_RADIUS = 19             # The tilt dial.
PANELS_BOTTOM = 230          # Nothing else should be drawn above this row in the panels' area.


def load_fonts():
    """The HUD's fonts. Call after pygame.init(); missing fonts fall back to pygame's own."""
    return {"header": pygame.font.SysFont("segoeui", 12, bold=True),
            "label": pygame.font.SysFont("segoeui", 15),
            "value": pygame.font.SysFont("consolas", 16, bold=True),
            "title": pygame.font.SysFont("segoeui", 26, bold=True)}


def draw_hud(screen, fonts, rocket):
    """Flight data on the left, engine and legs on the right."""
    _draw_flight_panel(screen, fonts, rocket, MARGIN, MARGIN)
    _draw_engine_panel(screen, fonts, rocket, screen.get_width() - MARGIN - PANEL_WIDTH, MARGIN)


# --- Warning colors: each one turns a value into "fine", "careful" or "danger" ---------

def descent_color(vy):
    """Falling faster than a leg can survive is red; getting close is amber."""
    if -vy > SAFE_SPEED:
        return DANGER_COLOR
    if -vy > SAFE_SPEED * 0.6:
        return WARN_COLOR
    return VALUE_COLOR


def tilt_color(tilt):
    """Past the landing limit is red; over 60% of it is amber."""
    if abs(tilt) > SAFE_ANGLE:
        return DANGER_COLOR
    if abs(tilt) > SAFE_ANGLE * 0.6:
        return WARN_COLOR
    return VALUE_COLOR


def fuel_color(fuel):
    """Under 20% of a full tank is red; under 40% is amber."""
    if fuel < START_FUEL * 0.2:
        return DANGER_COLOR
    if fuel < START_FUEL * 0.4:
        return WARN_COLOR
    return FUEL_COLOR


# --- The two panels -------------------------------------------------------------------

def _draw_flight_panel(screen, fonts, rocket, x, y):
    height = 2 * PADDING + 2 * HEADER_HEIGHT + 6 * ROW_HEIGHT
    panel(screen, x, y, height)
    y = y + PADDING
    y = header(screen, fonts, x, y, "FLIGHT", f"T+ {rocket.time:.1f} s")
    y = row(screen, fonts, x, y, "Height", f"{max(0.0, rocket.clearance()):.1f} m")
    y = row(screen, fonts, x, y, "Vertical", signed(rocket.vy, " m/s"), descent_color(rocket.vy))
    y = row(screen, fonts, x, y, "Sideways", signed(rocket.vx, " m/s"))
    on_pad = abs(rocket.pad_offset()) <= PAD_WIDTH / 2
    y = row(screen, fonts, x, y, "To pad", signed(rocket.pad_offset(), " m"),
             GOOD_COLOR if on_pad else VALUE_COLOR)

    y = header(screen, fonts, x, y, "ATTITUDE")
    # The two attitude values end early, to leave room for the dial on the right.
    value_right = x + PANEL_WIDTH - PADDING - 2 * DIAL_RADIUS - 14
    tilt = rocket.tilt()
    _draw_dial(screen, x + PANEL_WIDTH - PADDING - DIAL_RADIUS - 2, y + ROW_HEIGHT, tilt)
    y = row(screen, fonts, x, y, "Tilt", signed(math.degrees(tilt), "°"), tilt_color(tilt),
             value_right)
    spin_color = WARN_COLOR if abs(rocket.spin) > SETTLE_SPIN else VALUE_COLOR
    row(screen, fonts, x, y, "Spin", signed(math.degrees(rocket.spin), "°/s"), spin_color,
         value_right)


def _draw_engine_panel(screen, fonts, rocket, x, y):
    rows = 6 if rocket.impact_speed is not None else 5
    height = 2 * PADDING + 2 * HEADER_HEIGHT + rows * ROW_HEIGHT
    panel(screen, x, y, height)
    y = y + PADDING
    weight = (DRY_MASS + rocket.fuel) * rocket.gravity
    y = header(screen, fonts, x, y, "ENGINE", f"max TWR {MAX_THRUST / weight:.2f}")

    bar(screen, x, y, rocket.throttle, THROTTLE_COLOR)
    y = row(screen, fonts, x, y, "Throttle", f"{rocket.throttle:.0%}")
    bar(screen, x, y, rocket.fuel / START_FUEL, fuel_color(rocket.fuel))
    y = row(screen, fonts, x, y, "Fuel", f"{rocket.fuel:.1f} kg")
    _draw_nozzle_track(screen, x, y, rocket.gimbal / MAX_GIMBAL)
    y = row(screen, fonts, x, y, "Nozzle", signed(math.degrees(rocket.gimbal), "°"))

    y = header(screen, fonts, x, y, "LEGS")
    if any(rocket.legs_broken):
        state, color = "Broken", DANGER_COLOR
    elif rocket.leg_deploy == 0:
        state, color = "Stowed", VALUE_COLOR
    elif rocket.leg_deploy < 1:
        bar(screen, x, y, rocket.leg_deploy, GOOD_COLOR)
        state, color = f"{rocket.leg_deploy:.0%}", VALUE_COLOR
    else:
        state, color = "Open", GOOD_COLOR
    y = row(screen, fonts, x, y, "Legs", state, color)
    _draw_feet(screen, fonts, x, y, rocket)
    y = row(screen, fonts, x, y, "Feet", "")
    if rocket.impact_speed is not None:
        color = GOOD_COLOR if rocket.impact_speed <= SAFE_SPEED else DANGER_COLOR
        row(screen, fonts, x, y, "Touchdown", f"{rocket.impact_speed:.1f} m/s", color)


# --- Building blocks (also used by menu.py) ----------------------------------------------

def panel(screen, x, y, height, width=PANEL_WIDTH):
    """A see-through rounded box. Alpha only works on a surface made with SRCALPHA."""
    box = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.rect(box, PANEL_COLOR, box.get_rect(), border_radius=8)
    pygame.draw.rect(box, PANEL_EDGE_COLOR, box.get_rect(), width=1, border_radius=8)
    screen.blit(box, (x, y))


def header(screen, fonts, x, y, title, right_text=None, width=PANEL_WIDTH):
    """A small section title with a thin line under it, across a panel `width` wide.
    Returns the y below it."""
    left, right = x + PADDING, x + width - PADDING
    middle = y + HEADER_HEIGHT / 2 - 2
    text = fonts["header"].render(title, True, HEADER_COLOR)
    screen.blit(text, text.get_rect(midleft=(left, middle)))
    if right_text:
        text = fonts["header"].render(right_text, True, HEADER_COLOR)
        screen.blit(text, text.get_rect(midright=(right, middle)))
    pygame.draw.line(screen, PANEL_EDGE_COLOR, (left, y + HEADER_HEIGHT - 4),
                     (right, y + HEADER_HEIGHT - 4))
    return y + HEADER_HEIGHT


def row(screen, fonts, x, y, label, value, color=VALUE_COLOR, value_right=None):
    """A label on the left and its value lined up on the right. Returns the y below it."""
    middle = y + ROW_HEIGHT / 2
    if value_right is None:
        value_right = x + PANEL_WIDTH - PADDING
    text = fonts["label"].render(label, True, LABEL_COLOR)
    screen.blit(text, text.get_rect(midleft=(x + PADDING, middle)))
    if value:
        text = fonts["value"].render(value, True, color)
        screen.blit(text, text.get_rect(midright=(value_right, middle)))
    return y + ROW_HEIGHT


def bar(screen, x, y, fraction, color):
    """A horizontal bar in the row starting at y, filled from the left by fraction (0 to 1)."""
    left, width = x + BAR_LEFT, PANEL_WIDTH - BAR_LEFT - BAR_RIGHT
    top = y + ROW_HEIGHT / 2 - 4
    pygame.draw.rect(screen, TRACK_COLOR, (left, top, width, 8), border_radius=4)
    filled = round(width * min(1.0, max(0.0, fraction)))
    if filled > 0:
        pygame.draw.rect(screen, color, (left, top, filled, 8), border_radius=4)


def _draw_nozzle_track(screen, x, y, position):
    """A track with a center mark and a dot: -1 = nozzle full left, +1 = full right."""
    left, width = x + BAR_LEFT, PANEL_WIDTH - BAR_LEFT - BAR_RIGHT
    middle_y = y + ROW_HEIGHT / 2
    center_x = left + width / 2
    pygame.draw.line(screen, TRACK_COLOR, (left, middle_y), (left + width, middle_y), 3)
    pygame.draw.line(screen, LABEL_COLOR, (center_x, middle_y - 5), (center_x, middle_y + 5))
    dot_x = center_x + position * width / 2
    pygame.draw.circle(screen, THROTTLE_COLOR if position else VALUE_COLOR, (dot_x, middle_y), 5)


def _draw_dial(screen, center_x, center_y, tilt):
    """A round tilt dial: the rocket as a line, and marks at the landing limit each way."""
    center = (center_x, center_y)
    pygame.draw.circle(screen, TRACK_COLOR, center, DIAL_RADIUS)
    for limit in (-SAFE_ANGLE, SAFE_ANGLE):
        # Straight up is (0, -1) on screen, and clockwise tilt leans right: (sin, -cos).
        dx, dy = math.sin(limit), -math.cos(limit)
        pygame.draw.line(screen, WARN_COLOR, (center_x + dx * (DIAL_RADIUS - 6), center_y + dy * (DIAL_RADIUS - 6)),
                         (center_x + dx * DIAL_RADIUS, center_y + dy * DIAL_RADIUS), 2)
    dx, dy = math.sin(tilt), -math.cos(tilt)
    nose = (center_x + dx * (DIAL_RADIUS - 3), center_y + dy * (DIAL_RADIUS - 3))
    tail = (center_x - dx * (DIAL_RADIUS - 3), center_y - dy * (DIAL_RADIUS - 3))
    pygame.draw.line(screen, tilt_color(tilt), tail, nose, 4)
    pygame.draw.circle(screen, tilt_color(tilt), nose, 3)          # A dot marks the nose.


def _draw_feet(screen, fonts, x, y, rocket):
    """One dot per foot, right-aligned: green = on the ground, grey = up, red = broken."""
    middle_y = y + ROW_HEIGHT / 2
    right = x + PANEL_WIDTH - PADDING
    for i, (name, touching, broken) in enumerate(zip(("L", "R"), rocket.foot_contacts,
                                                     rocket.legs_broken)):
        color = DANGER_COLOR if broken else GOOD_COLOR if touching else TRACK_COLOR
        dot_x = right - 52 + i * 34
        pygame.draw.circle(screen, color, (dot_x, middle_y), 6)
        text = fonts["header"].render(name, True, LABEL_COLOR)
        screen.blit(text, text.get_rect(midleft=(dot_x + 9, middle_y)))


# --- The result -----------------------------------------------------------------------

def wrap(text, font, max_width):
    """Split text into lines that each fit within max_width pixels, breaking between words."""
    lines = []
    for word in text.split():
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and font.size(candidate)[0] <= max_width:
            lines[-1] = candidate                    # The word still fits on this line...
        else:
            lines.append(word)                       # ...or it starts a new one.
    return lines


def draw_result(screen, fonts, rocket, outcome=None, footer="R RESTART  ·  M MENU"):
    """Once the flight is over: the outcome, why, and how to go on, in a centered panel.

    outcome: how it ended, if decided by someone other than the physics. The AI environment
    also ends episodes as "out_of_bounds" or "timeout" while the rocket is still flying.
    None = the rocket's own status. footer: the small line at the bottom.
    """
    if outcome is None:
        outcome = rocket.status
    if outcome == "flying":
        return
    # A dictionary looks up the title and color for each outcome.
    title, color = {"landed": ("LANDED", LANDED_COLOR),
                    "off_pad": ("LANDED OFF PAD", OFF_PAD_COLOR),
                    "crashed": ("CRASHED", CRASHED_COLOR),
                    "out_of_bounds": ("OUT OF BOUNDS", OFF_PAD_COLOR),
                    "timeout": ("TIME UP", OFF_PAD_COLOR)}[outcome]
    details = []
    if outcome == "landed":
        details.append(f"Touchdown {rocket.impact_speed:.1f} m/s, {rocket.fuel:.1f} kg fuel left")
    elif outcome == "off_pad":
        missed_by = abs(rocket.pad_offset()) - PAD_WIDTH / 2
        details.append(f"Missed the pad by {missed_by:.1f} m")
    elif outcome == "crashed":
        details.append(rocket.crash_reason.capitalize())
        if rocket.exploded():
            details.append(f"The body hit at {rocket.body_impact_speed:.1f} m/s and exploded")
    elif outcome == "out_of_bounds":
        details.append(f"Flew off to {abs(rocket.pad_offset()):.0f} m from the pad, "
                       f"{max(0.0, rocket.clearance()):.0f} m up")
    else:
        details.append(f"Still flying after {rocket.time:.0f} s")
    message_panel(screen, fonts, title, color, details, footer)


def draw_paused(screen, fonts):
    """The game is paused: dim the frozen scene, then say so on top, and how to go on."""
    shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    shade.fill(PAUSE_SHADE_COLOR)
    screen.blit(shade, (0, 0))
    message_panel(screen, fonts, "PAUSED", VALUE_COLOR, ["The flight is frozen."],
                  "SPACE RESUME  ·  M MENU")


def message_panel(screen, fonts, title, color, details, footer):
    """A centered panel: a big title, a few lines of detail, and a small footer.

    It sits at the top center, in the gap between the two data panels, so it never covers
    the rocket. Long lines wrap to fit that gap.
    """
    gap = screen.get_width() - 2 * (MARGIN + PANEL_WIDTH) - 2 * MARGIN
    inner = gap - 2 * PADDING
    lines = [line for text in details for line in wrap(text, fonts["label"], inner)]

    # Render every line first: their sizes decide how big the panel must be.
    images = [fonts["title"].render(title, True, color)]
    images += [fonts["label"].render(line, True, VALUE_COLOR) for line in lines]
    images.append(fonts["header"].render(footer, True, HEADER_COLOR))
    gaps = [4] + [0] * (len(lines) - 1) + [8]        # Space above each line after the title.
    width = min(gap, max(image.get_width() for image in images) + 2 * 20)
    height = sum(image.get_height() for image in images) + sum(gaps) + 2 * 10
    x, y = (screen.get_width() - width) / 2, MARGIN
    panel(screen, x, y, height, width)
    y = y + 10
    for image, space in zip(images, [0] + gaps):
        y = y + space
        screen.blit(image, image.get_rect(midtop=(screen.get_width() / 2, y)))
        y = y + image.get_height()


# --- The controls ---------------------------------------------------------------------

# What the keys do, for each game state: (key, ..., action).
FLIGHT_CONTROLS = [("W", "S", "throttle"), ("Z", "full"), ("X", "cut"), ("A", "D", "nozzle"),
                   ("Space", "pause"), ("R", "restart"), ("M", "menu"), ("Esc", "home")]
MENU_CONTROLS = [("↑", "↓", "choose"), ("←", "→", "change"),
                 ("Space", "Enter", "start"), ("Esc", "home")]
HOME_CONTROLS = [("↑", "↓", "choose"), ("Enter", "open"), ("Esc", "quit")]
STAGES_CONTROLS = [("↑", "↓", "choose"), ("Enter", "save"), ("Esc", "home")]
PILOTS_CONTROLS = [("↑", "↓", "choose"), ("←", "→", "stage"), ("Enter", "watch"),
                   ("Esc", "home")]
WATCH_CONTROLS = [("Space", "pause"), ("N", "next"), ("F", "speed"), ("Esc", "pilots")]
LAB_CONTROLS = [("Enter", "start"), ("Esc", "home (training goes on)")]
KEY_COLOR = (236, 240, 242)              # Key caps, on the dark ground.
KEY_TEXT_COLOR = (40, 48, 52)
CONTROLS_TEXT_COLOR = (205, 214, 219)


def draw_controls(screen, fonts, controls):
    """A line of key caps along the bottom, so the game explains itself."""
    # First lay everything out from left to right, as (kind, image) pieces...
    pieces = []
    for *keys, action in controls:
        for key in keys:
            pieces.append(("key", fonts["header"].render(key, True, KEY_TEXT_COLOR)))
        pieces.append(("text", fonts["header"].render(action, True, CONTROLS_TEXT_COLOR)))
    spacing = {"key": 4, "text": 16}                   # Space after a key cap / after its action.
    widths = [max(image.get_width() + 10, 20) if kind == "key" else image.get_width()
              for kind, image in pieces]
    total = sum(widths) + sum(spacing[kind] for kind, _ in pieces) - spacing["text"]
    # ...then draw them, starting where the whole line ends up centered.
    x = (screen.get_width() - total) / 2
    middle = screen.get_height() - 20
    for (kind, image), width in zip(pieces, widths):
        if kind == "key":
            pygame.draw.rect(screen, KEY_COLOR, (x, middle - 10, width, 20), border_radius=4)
            screen.blit(image, image.get_rect(center=(x + width / 2, middle)))
        else:
            screen.blit(image, image.get_rect(midleft=(x, middle)))
        x = x + width + spacing[kind]
