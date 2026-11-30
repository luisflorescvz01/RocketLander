"""The start menu: a side panel to change the start settings, and a button to start the flight."""

import dataclasses

import pygame

from hud import (
    MARGIN, PANEL_WIDTH, PADDING, ROW_HEIGHT, DANGER_COLOR, GOOD_COLOR, HEADER_COLOR,
    LABEL_COLOR, VALUE_COLOR, header, panel, row, signed,
)
from physics import DRY_MASS, MAX_THRUST, StartSettings

MENU_WIDTH = MARGIN + PANEL_WIDTH + MARGIN   # Screen width the menu takes, from the left edge.
BUTTON_HEIGHT = 44
BUTTON_HOVER_COLOR = (40, 165, 110)          # The Start button under the mouse: a bit lighter.
BUTTON_TEXT_COLOR = (255, 255, 255)
SELECTED_COLOR = (226, 235, 240)             # Behind the row the arrow keys change.
SMALL_BUTTON_COLOR = (226, 233, 237)         # Arrows, presets and Reset.
SMALL_BUTTON_HOVER_COLOR = (205, 216, 222)
ARROW_SIZE = 18                              # The ‹ and › buttons, pixels.
VALUE_WIDTH = 92                             # Room for the value between them.


@dataclasses.dataclass
class Field:
    """One changeable start setting: which one, how it's shown, and its limits."""
    name: str            # The StartSettings attribute it changes, like "height".
    label: str           # What the menu calls it.
    low: float           # Smallest allowed value.
    high: float          # Largest allowed value.
    step: float          # How much one press changes it.
    unit: str
    decimals: int = 0    # Decimals shown, for values without a sign.
    has_sign: bool = False   # Show "+" or "-": for directions, like left / right.

    def show(self, value):
        """The value as the menu shows it, with its unit."""
        if self.has_sign:
            return signed(value, self.unit)
        return f"{value:.{self.decimals}f}{self.unit}"


FIELDS = [
    Field("height", "Altitude", 10, 100, 5, " m"),
    Field("x", "From pad", -40, 40, 1, " m", has_sign=True),
    Field("vy", "Vertical", -20, 10, 1, " m/s", has_sign=True),
    Field("vx", "Sideways", -10, 10, 0.5, " m/s", has_sign=True),
    Field("angle", "Tilt", -30, 30, 1, "°", has_sign=True),
    Field("fuel", "Fuel", 5, 30, 1, " kg"),
    Field("gravity", "Gravity", 1.0, 15.0, 0.25, " m/s²", decimals=2),
]
GRAVITY_PRESETS = [("Moon", 1.62), ("Mars", 3.71), ("Earth", 9.81)]


class Menu:
    """The settings the next flight will start with, and the panel to change them."""

    def __init__(self):
        self.settings = StartSettings()
        self.selected = 0        # Which row (an index into FIELDS) the arrow keys change.
        # Everything clickable, as (rectangle, action) pairs. It's rebuilt by every draw(),
        # so clicks always match what's on screen.
        self.buttons = []

    # --- Changing the settings ----------------------------------------------------------

    def change(self, index, direction):
        """Move one setting up (direction +1) or down (-1) by its step, within its limits."""
        field = FIELDS[index]
        value = getattr(self.settings, field.name) + direction * field.step
        # round() removes tiny float errors (0.1 + 0.2 = 0.30000000000000004), and float()
        # keeps it a float even when it was clamped to a whole-number limit like -10.
        value = float(round(min(field.high, max(field.low, value)), 2))
        self.set(field.name, value)

    def set(self, name, value):
        """Set one setting by name. A new StartSettings replaces the old one instead of
        changing it, so a rocket created from the old settings is never affected."""
        self.settings = dataclasses.replace(self.settings, **{name: value})

    def handle_key(self, key):
        """Arrow keys: up / down choose a row, left / right change its value."""
        if key == pygame.K_UP:
            self.selected = (self.selected - 1) % len(FIELDS)    # % wraps around the ends.
        elif key == pygame.K_DOWN:
            self.selected = (self.selected + 1) % len(FIELDS)
        elif key == pygame.K_LEFT:
            self.change(self.selected, -1)
        elif key == pygame.K_RIGHT:
            self.change(self.selected, +1)

    def click(self, position):
        """Handle a mouse click at this (x, y). Returns "start" if it hit Start, else None."""
        for rectangle, action in self.buttons:
            if not rectangle.collidepoint(position):
                continue
            kind = action[0]
            if kind == "start":
                return "start"
            if kind == "reset":
                self.settings = StartSettings()
            elif kind == "change":
                _, index, direction = action
                self.selected = index
                self.change(index, direction)
            elif kind == "select":
                self.selected = action[1]
            elif kind == "preset":
                self.set("gravity", action[1])
            return None
        return None

    # --- Drawing ------------------------------------------------------------------------

    def draw(self, screen, fonts, bottom):
        """The side panel, from the top of the window down to the pixel row `bottom`."""
        self.buttons = []
        mouse = pygame.mouse.get_pos()
        x, y = MARGIN, MARGIN
        panel(screen, x, y, bottom - y)
        left, right = x + PADDING, x + PANEL_WIDTH - PADDING

        y = y + PADDING
        title = fonts["title"].render("ROCKETLANDER", True, VALUE_COLOR)
        screen.blit(title, (left, y))
        y = y + title.get_height()
        subtitle = fonts["label"].render("Land the booster on the pad.", True, LABEL_COLOR)
        screen.blit(subtitle, (left, y))
        y = y + subtitle.get_height() + 12

        y = header(screen, fonts, x, y, "START")
        for index, field in enumerate(FIELDS):
            if field.name == "gravity":
                y = header(screen, fonts, x, y + 6, "WORLD")
            y = self._draw_field(screen, fonts, x, y, index, field, mouse)

        # Gravity presets: three small buttons. The one matching the current gravity is green.
        width = (PANEL_WIDTH - 2 * PADDING - 2 * 6) / 3
        for i, (name, gravity) in enumerate(GRAVITY_PRESETS):
            rectangle = pygame.Rect(left + i * (width + 6), y + 2, width, 20)
            active = self.settings.gravity == gravity
            self._small_button(screen, fonts, rectangle, f"{name} {gravity}", mouse,
                               GOOD_COLOR if active else None)
            self.buttons.append((rectangle, ("preset", gravity)))
        y = y + 26

        # Can the engine lift a full rocket here? Below 1 it can't even hover.
        s = self.settings
        twr = MAX_THRUST / ((DRY_MASS + s.fuel) * s.gravity)
        row(screen, fonts, x, y, "Max TWR", f"{twr:.2f}", DANGER_COLOR if twr < 1 else VALUE_COLOR)

        # Reset and Start, side by side at the bottom of the panel.
        top = bottom - PADDING - BUTTON_HEIGHT
        reset = pygame.Rect(left, top, 70, BUTTON_HEIGHT)
        self._small_button(screen, fonts, reset, "RESET", mouse)
        self.buttons.append((reset, ("reset",)))
        start = pygame.Rect(reset.right + 8, top, right - reset.right - 8, BUTTON_HEIGHT)
        hovered = start.collidepoint(mouse)
        pygame.draw.rect(screen, BUTTON_HOVER_COLOR if hovered else GOOD_COLOR, start,
                         border_radius=8)
        label = fonts["title"].render("START", True, BUTTON_TEXT_COLOR)
        screen.blit(label, label.get_rect(center=start.center))
        self.buttons.append((start, ("start",)))
        hint = fonts["header"].render("OR PRESS SPACE / ENTER", True, LABEL_COLOR)
        screen.blit(hint, hint.get_rect(midbottom=(start.centerx, start.top - 6)))

    def _draw_field(self, screen, fonts, x, y, index, field, mouse):
        """One setting: its label, then ‹ value ›. Returns the y below it."""
        right = x + PANEL_WIDTH - PADDING
        middle = y + ROW_HEIGHT / 2
        whole_row = pygame.Rect(x + 4, y, PANEL_WIDTH - 8, ROW_HEIGHT)
        if index == self.selected:
            pygame.draw.rect(screen, SELECTED_COLOR, whole_row, border_radius=4)
        self.buttons.append((whole_row, ("select", index)))   # Clicking the row selects it.
        # The arrows go first in the list, so a click on them changes instead of selects.
        more = pygame.Rect(right - ARROW_SIZE, middle - ARROW_SIZE / 2, ARROW_SIZE, ARROW_SIZE)
        less = more.move(-(ARROW_SIZE + VALUE_WIDTH), 0)
        for rectangle, direction in ((less, -1), (more, +1)):
            self._arrow_button(screen, rectangle, direction, mouse)
            self.buttons.insert(0, (rectangle, ("change", index, direction)))

        text = fonts["label"].render(field.label, True, LABEL_COLOR)
        screen.blit(text, text.get_rect(midleft=(x + PADDING, middle)))
        value = fonts["value"].render(field.show(getattr(self.settings, field.name)), True,
                                      VALUE_COLOR)
        screen.blit(value, value.get_rect(center=((less.right + more.left) / 2, middle)))
        return y + ROW_HEIGHT

    def _arrow_button(self, screen, rectangle, direction, mouse):
        """A small square with a triangle pointing left (-1) or right (+1)."""
        hovered = rectangle.collidepoint(mouse)
        pygame.draw.rect(screen, SMALL_BUTTON_HOVER_COLOR if hovered else SMALL_BUTTON_COLOR,
                         rectangle, border_radius=4)
        cx, cy = rectangle.center
        tip, back = cx + 3 * direction, cx - 3 * direction
        pygame.draw.polygon(screen, VALUE_COLOR, [(tip, cy), (back, cy - 4), (back, cy + 4)])

    def _small_button(self, screen, fonts, rectangle, text, mouse, fill=None):
        """A small rounded button with a text label; `fill` colors it (white text) if given."""
        if fill is None:
            fill = SMALL_BUTTON_HOVER_COLOR if rectangle.collidepoint(mouse) else SMALL_BUTTON_COLOR
            color = HEADER_COLOR if fill == SMALL_BUTTON_COLOR else VALUE_COLOR
        else:
            color = BUTTON_TEXT_COLOR
        pygame.draw.rect(screen, fill, rectangle, border_radius=4)
        label = fonts["header"].render(text, True, color)
        screen.blit(label, label.get_rect(center=rectangle.center))
