"""The start menu: a side panel showing the start settings, and a button to start the flight."""

import pygame

from hud import (
    MARGIN, PANEL_WIDTH, PADDING, DANGER_COLOR, GOOD_COLOR,
    LABEL_COLOR, VALUE_COLOR, header, panel, row, signed,
)
from physics import DRY_MASS, MAX_THRUST, StartSettings

MENU_WIDTH = MARGIN + PANEL_WIDTH + MARGIN   # Screen width the menu takes, from the left edge.
BUTTON_HEIGHT = 44
BUTTON_HOVER_COLOR = (40, 165, 110)          # The Start button under the mouse: a bit lighter.
BUTTON_TEXT_COLOR = (255, 255, 255)


class Menu:
    """The settings the next flight will start with, and the panel that shows them."""

    def __init__(self):
        self.settings = StartSettings()
        # Where the Start button was last drawn. Clicks are checked against it, so it is only
        # known after the first draw(); until then it's an empty rectangle nothing can hit.
        self.start_button = pygame.Rect(0, 0, 0, 0)

    def clicked_start(self, position):
        """True if a mouse click at this (x, y) pixel position hit the Start button."""
        return self.start_button.collidepoint(position)

    def draw(self, screen, fonts, bottom):
        """The side panel, from the top of the window down to the pixel row `bottom`."""
        x, y = MARGIN, MARGIN
        panel(screen, x, y, bottom - y)
        left = x + PADDING

        y = y + PADDING
        title = fonts["title"].render("ROCKETLANDER", True, VALUE_COLOR)
        screen.blit(title, (left, y))
        y = y + title.get_height()
        subtitle = fonts["label"].render("Land the booster on the pad.", True, LABEL_COLOR)
        screen.blit(subtitle, (left, y))
        y = y + subtitle.get_height() + 12

        s = self.settings
        y = header(screen, fonts, x, y, "START")
        y = row(screen, fonts, x, y, "Altitude", f"{s.height:.0f} m")
        y = row(screen, fonts, x, y, "From pad", signed(s.x, " m"))
        y = row(screen, fonts, x, y, "Vertical", signed(s.vy, " m/s"))
        y = row(screen, fonts, x, y, "Sideways", signed(s.vx, " m/s"))
        y = row(screen, fonts, x, y, "Tilt", signed(s.angle, "°"))
        y = row(screen, fonts, x, y, "Fuel", f"{s.fuel:.0f} kg")
        y = header(screen, fonts, x, y + 6, "WORLD")
        y = row(screen, fonts, x, y, "Gravity", f"{s.gravity:.2f} m/s²")
        # Can the engine lift a full rocket here? Below 1 it can't even hover.
        twr = MAX_THRUST / ((DRY_MASS + s.fuel) * s.gravity)
        row(screen, fonts, x, y, "Max TWR", f"{twr:.2f}", DANGER_COLOR if twr < 1 else VALUE_COLOR)

        # The Start button, at the bottom of the panel. It lights up under the mouse.
        self.start_button = pygame.Rect(left, bottom - PADDING - BUTTON_HEIGHT,
                                        PANEL_WIDTH - 2 * PADDING, BUTTON_HEIGHT)
        hovered = self.start_button.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(screen, BUTTON_HOVER_COLOR if hovered else GOOD_COLOR,
                         self.start_button, border_radius=8)
        label = fonts["title"].render("START", True, BUTTON_TEXT_COLOR)
        screen.blit(label, label.get_rect(center=self.start_button.center))
        hint = fonts["header"].render("OR PRESS SPACE / ENTER", True, LABEL_COLOR)
        screen.blit(hint, hint.get_rect(midbottom=(self.start_button.centerx,
                                                   self.start_button.top - 6)))
