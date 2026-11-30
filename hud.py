"""The on-screen information: two panels of flight data and the result message.

Only reads the rocket's state; never changes it.
"""

import math

import pygame

from physics import (
    GRAVITY, DRY_MASS, START_FUEL, MAX_THRUST, MAX_GIMBAL, PAD_WIDTH,
    SAFE_SPEED, SAFE_ANGLE, SETTLE_SPIN,
)

TEXT_COLOR = (30, 40, 45)
LANDED_COLOR = (20, 120, 80)
OFF_PAD_COLOR = (170, 110, 20)
CRASHED_COLOR = (180, 50, 40)

# Panel colors. The fourth number is alpha (opacity): 0 = invisible, 255 = solid.
PANEL_COLOR = (250, 252, 253, 215)
PANEL_EDGE_COLOR = (185, 198, 205)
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
            "value": pygame.font.SysFont("consolas", 16, bold=True)}


def draw_hud(screen, fonts, rocket):
    """Flight data on the left, engine and legs on the right."""
    _draw_flight_panel(screen, fonts, rocket, MARGIN, MARGIN)
    _draw_engine_panel(screen, fonts, rocket, screen.get_width() - MARGIN - PANEL_WIDTH, MARGIN)


def signed(value, unit):
    """A number with its sign, one decimal and a unit: +1.2 m/s. Rounding first means a tiny
    negative number shows as +0.0, not -0.0."""
    return f"{round(value, 1) + 0.0:+.1f}{unit}"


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
    _panel(screen, x, y, height)
    y = y + PADDING
    y = _header(screen, fonts, x, y, "FLIGHT", f"T+ {rocket.time:.1f} s")
    y = _row(screen, fonts, x, y, "Height", f"{max(0.0, rocket.clearance()):.1f} m")
    y = _row(screen, fonts, x, y, "Vertical", signed(rocket.vy, " m/s"), descent_color(rocket.vy))
    y = _row(screen, fonts, x, y, "Sideways", signed(rocket.vx, " m/s"))
    on_pad = abs(rocket.pad_offset()) <= PAD_WIDTH / 2
    y = _row(screen, fonts, x, y, "To pad", signed(rocket.pad_offset(), " m"),
             GOOD_COLOR if on_pad else VALUE_COLOR)

    y = _header(screen, fonts, x, y, "ATTITUDE")
    # The two attitude values end early, to leave room for the dial on the right.
    value_right = x + PANEL_WIDTH - PADDING - 2 * DIAL_RADIUS - 14
    tilt = rocket.tilt()
    _draw_dial(screen, x + PANEL_WIDTH - PADDING - DIAL_RADIUS - 2, y + ROW_HEIGHT, tilt)
    y = _row(screen, fonts, x, y, "Tilt", signed(math.degrees(tilt), "°"), tilt_color(tilt),
             value_right)
    spin_color = WARN_COLOR if abs(rocket.spin) > SETTLE_SPIN else VALUE_COLOR
    _row(screen, fonts, x, y, "Spin", signed(math.degrees(rocket.spin), "°/s"), spin_color,
         value_right)


def _draw_engine_panel(screen, fonts, rocket, x, y):
    rows = 6 if rocket.impact_speed is not None else 5
    height = 2 * PADDING + 2 * HEADER_HEIGHT + rows * ROW_HEIGHT
    _panel(screen, x, y, height)
    y = y + PADDING
    weight = (DRY_MASS + rocket.fuel) * GRAVITY
    y = _header(screen, fonts, x, y, "ENGINE", f"max TWR {MAX_THRUST / weight:.2f}")

    _bar(screen, x, y, rocket.throttle, THROTTLE_COLOR)
    y = _row(screen, fonts, x, y, "Throttle", f"{rocket.throttle:.0%}")
    _bar(screen, x, y, rocket.fuel / START_FUEL, fuel_color(rocket.fuel))
    y = _row(screen, fonts, x, y, "Fuel", f"{rocket.fuel:.1f} kg")
    _draw_nozzle_track(screen, x, y, rocket.gimbal / MAX_GIMBAL)
    y = _row(screen, fonts, x, y, "Nozzle", signed(math.degrees(rocket.gimbal), "°"))

    y = _header(screen, fonts, x, y, "LEGS")
    if any(rocket.legs_broken):
        state, color = "Broken", DANGER_COLOR
    elif rocket.leg_deploy == 0:
        state, color = "Stowed", VALUE_COLOR
    elif rocket.leg_deploy < 1:
        _bar(screen, x, y, rocket.leg_deploy, GOOD_COLOR)
        state, color = f"{rocket.leg_deploy:.0%}", VALUE_COLOR
    else:
        state, color = "Open", GOOD_COLOR
    y = _row(screen, fonts, x, y, "Legs", state, color)
    _draw_feet(screen, fonts, x, y, rocket)
    y = _row(screen, fonts, x, y, "Feet", "")
    if rocket.impact_speed is not None:
        color = GOOD_COLOR if rocket.impact_speed <= SAFE_SPEED else DANGER_COLOR
        _row(screen, fonts, x, y, "Touchdown", f"{rocket.impact_speed:.1f} m/s", color)


# --- Building blocks ------------------------------------------------------------------

def _panel(screen, x, y, height):
    """A see-through rounded box. Alpha only works on a surface made with SRCALPHA."""
    box = pygame.Surface((PANEL_WIDTH, height), pygame.SRCALPHA)
    pygame.draw.rect(box, PANEL_COLOR, box.get_rect(), border_radius=8)
    pygame.draw.rect(box, PANEL_EDGE_COLOR, box.get_rect(), width=1, border_radius=8)
    screen.blit(box, (x, y))


def _header(screen, fonts, x, y, title, right_text=None):
    """A small section title with a thin line under it. Returns the y below it."""
    left, right = x + PADDING, x + PANEL_WIDTH - PADDING
    middle = y + HEADER_HEIGHT / 2 - 2
    text = fonts["header"].render(title, True, HEADER_COLOR)
    screen.blit(text, text.get_rect(midleft=(left, middle)))
    if right_text:
        text = fonts["header"].render(right_text, True, HEADER_COLOR)
        screen.blit(text, text.get_rect(midright=(right, middle)))
    pygame.draw.line(screen, PANEL_EDGE_COLOR, (left, y + HEADER_HEIGHT - 4),
                     (right, y + HEADER_HEIGHT - 4))
    return y + HEADER_HEIGHT


def _row(screen, fonts, x, y, label, value, color=VALUE_COLOR, value_right=None):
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


def _bar(screen, x, y, fraction, color):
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

def draw_result(screen, big_font, font, rocket):
    """The outcome, centered on screen, once the flight is over."""
    if rocket.status == "flying":
        return
    # A dictionary looks up the title and color for each outcome.
    title, color = {"landed": ("LANDED", LANDED_COLOR),
                    "off_pad": ("LANDED OFF PAD", OFF_PAD_COLOR),
                    "crashed": ("CRASHED", CRASHED_COLOR)}[rocket.status]
    message = big_font.render(title, True, color)
    # Up to two short lines under the title: why, then how to try again.
    hints = []
    if rocket.status == "off_pad":
        missed_by = abs(rocket.pad_offset()) - PAD_WIDTH / 2
        hints.append(f"Missed the pad by {missed_by:.1f} m")
    elif rocket.crash_reason:
        hints.append(rocket.crash_reason.capitalize())
    hints.append("Press R to restart")
    # get_rect(center=...) positions an image by its middle instead of its corner.
    center_x, top = screen.get_width() / 2, screen.get_height() / 3
    screen.blit(message, message.get_rect(center=(center_x, top)))
    for i, text in enumerate(hints):
        hint = font.render(text, True, TEXT_COLOR)
        screen.blit(hint, hint.get_rect(center=(center_x, top + 45 + i * 24)))
