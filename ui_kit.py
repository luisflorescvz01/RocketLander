"""Small building blocks shared by the screens: clickable buttons, and how to draw a choice.

Like hud.py, it keeps "what is where" (a Button: a rectangle and what it does) apart from
drawing, so which button a click hits can be tested without a window.
"""

from dataclasses import dataclass

import pygame

from hud import GOOD_COLOR, HEADER_COLOR, LABEL_COLOR, TRACK_COLOR, VALUE_COLOR

CHOICE_COLOR = (238, 243, 245)           # A choice's background.
CHOICE_HOVER_COLOR = (226, 235, 240)     # Under the mouse, or picked with the arrow keys.
DISABLED_TEXT_COLOR = (160, 172, 178)


@dataclass
class Button:
    """A clickable rectangle, and the action it stands for (any value the screen chooses)."""
    rect: pygame.Rect
    action: object
    enabled: bool = True


def hit(buttons, position):
    """The action of the first enabled button at this (x, y), or None."""
    for button in buttons:
        if button.enabled and button.rect.collidepoint(position):
            return button.action
    return None


def draw_choice(surface, fonts, rect, title, detail, selected=False, enabled=True, note=None):
    """A big choice in a list: a title, a line of detail, and maybe a small note on the right.

    The selected one gets a darker background and a green bar on its left edge. A disabled
    one is drawn faded, with its note (like "coming in step 27") saying why.
    """
    fill = CHOICE_HOVER_COLOR if selected and enabled else CHOICE_COLOR
    pygame.draw.rect(surface, fill, rect, border_radius=6)
    if selected and enabled:
        pygame.draw.rect(surface, GOOD_COLOR, (rect.x, rect.y + 8, 4, rect.height - 16),
                         border_radius=2)
    title_color = VALUE_COLOR if enabled else DISABLED_TEXT_COLOR
    detail_color = LABEL_COLOR if enabled else DISABLED_TEXT_COLOR
    title_image = fonts["title"].render(title, True, title_color)
    detail_image = fonts["label"].render(detail, True, detail_color)
    surface.blit(title_image, (rect.x + 16, rect.y + 8))
    surface.blit(detail_image, (rect.x + 16, rect.y + 10 + title_image.get_height()))
    if note:
        note_image = fonts["header"].render(note, True, HEADER_COLOR if enabled else TRACK_COLOR)
        surface.blit(note_image, note_image.get_rect(topright=(rect.right - 12, rect.y + 12)))
