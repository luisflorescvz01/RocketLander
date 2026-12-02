"""Small building blocks shared by the screens.

    Button, hit()     a clickable rectangle, and which one a click lands on
    draw_choice()     a big choice in a list, like on the Home screen
    TextInput         a box to type a name into
    ListView          a list to pick from, that scrolls when it's longer than its box
    ValueEditor       one start setting as a default, a fixed value, or a random range

Like hud.py, each keeps its state and what keys and clicks do apart from drawing, so all
of that can be tested without a window. The widgets that hold state know their own
rectangle (where they are on screen), which a screen chooses when it creates them.
"""

import string
from dataclasses import dataclass

import pygame

from hud import (
    DANGER_COLOR, GOOD_COLOR, HEADER_COLOR, LABEL_COLOR, TRACK_COLOR, VALUE_COLOR,
)
from physics import StartSettings

CHOICE_COLOR = (238, 243, 245)           # A choice's background.
CHOICE_HOVER_COLOR = (226, 235, 240)     # Under the mouse, or picked with the arrow keys.
DISABLED_TEXT_COLOR = (160, 172, 178)
BOX_COLOR = (255, 255, 255)              # Inside a text box or a list.
BOX_EDGE_COLOR = (185, 198, 205)
FOCUS_EDGE_COLOR = GOOD_COLOR            # The edge of the box you're typing into.
SCROLLBAR_COLOR = (200, 210, 216)
SMALL_BUTTON_COLOR = (226, 233, 237)     # Arrows and mode chips (as in the start menu).
SMALL_BUTTON_HOVER_COLOR = (205, 216, 222)
# What a pilot or stage name may be made of: they become folder and file names.
NAME_CHARACTERS = string.ascii_letters + string.digits + "-_"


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


def small_button(surface, fonts, rect, text, mouse, fill=None, enabled=True):
    """A small rounded button with a text label; `fill` colors it (white text) if given.
    A disabled one is drawn faded, and doesn't light up under the mouse."""
    if not enabled:
        pygame.draw.rect(surface, CHOICE_COLOR, rect, border_radius=4)
        label = fonts["header"].render(text, True, DISABLED_TEXT_COLOR)
        surface.blit(label, label.get_rect(center=rect.center))
        return
    if fill is None:
        fill = SMALL_BUTTON_HOVER_COLOR if rect.collidepoint(mouse) else SMALL_BUTTON_COLOR
        color = VALUE_COLOR
    else:
        color = (255, 255, 255)
    pygame.draw.rect(surface, fill, rect, border_radius=4)
    label = fonts["header"].render(text, True, color)
    surface.blit(label, label.get_rect(center=rect.center))


def arrow_button(surface, rect, direction, mouse):
    """A small square with a triangle pointing left (-1) or right (+1)."""
    hovered = rect.collidepoint(mouse)
    pygame.draw.rect(surface, SMALL_BUTTON_HOVER_COLOR if hovered else SMALL_BUTTON_COLOR, rect,
                     border_radius=4)
    cx, cy = rect.center
    tip, back = cx + 3 * direction, cx - 3 * direction
    pygame.draw.polygon(surface, VALUE_COLOR, [(tip, cy), (back, cy - 4), (back, cy + 4)])


# --- TextInput ---------------------------------------------------------------------------------

class TextInput:
    """A one-line box to type into, like a pilot's name.

    allowed: the characters that may be typed (None: any printable one).
    check: a function that returns an error message for a bad text, or None if it's fine.
    It only takes keys while it has focus: a screen gives it focus when it's clicked.
    """

    def __init__(self, rect, text="", max_length=32, allowed=None, check=None,
                 placeholder=""):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.max_length = max_length
        self.allowed = allowed
        self.check = check
        self.placeholder = placeholder        # Shown faded while the box is empty.
        self.focused = False

    def error(self):
        """What's wrong with the text, or None."""
        return self.check(self.text) if self.check else None

    def handle(self, event):
        """Type or delete one character. Returns True if the event was used."""
        if not self.focused or event.type != pygame.KEYDOWN:
            return False
        if event.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
            return True
        character = event.unicode
        if (len(character) == 1 and character.isprintable()
                and (self.allowed is None or character in self.allowed)
                and len(self.text) < self.max_length):
            self.text = self.text + character
            return True
        return False

    def draw(self, surface, fonts):
        edge = FOCUS_EDGE_COLOR if self.focused else BOX_EDGE_COLOR
        pygame.draw.rect(surface, BOX_COLOR, self.rect, border_radius=4)
        pygame.draw.rect(surface, edge, self.rect, width=2 if self.focused else 1,
                         border_radius=4)
        shown = self.text or self.placeholder
        color = VALUE_COLOR if self.text else DISABLED_TEXT_COLOR
        image = fonts["value"].render(shown, True, color)
        surface.blit(image, image.get_rect(midleft=(self.rect.x + 8, self.rect.centery)))
        # A blinking caret after the text, while typing: half a second on, half off.
        if self.focused and pygame.time.get_ticks() // 500 % 2 == 0:
            x = self.rect.x + 8 + (image.get_width() if self.text else 0) + 1
            pygame.draw.line(surface, VALUE_COLOR, (x, self.rect.y + 6),
                             (x, self.rect.bottom - 7), 2)
        problem = self.error()
        if problem and self.text:
            note = fonts["header"].render(problem, True, DANGER_COLOR)
            surface.blit(note, (self.rect.x, self.rect.bottom + 3))


# --- ListView ----------------------------------------------------------------------------------

class ListView:
    """A list to pick from: one row per (title, detail) item. It scrolls when there are more
    rows than fit in its box.

    handle() returns "select" when the selection moved, "activate" for Enter or a click on
    the row that was already selected (like opening it), and None otherwise.
    """

    def __init__(self, rect, items=(), row_height=44):
        self.rect = pygame.Rect(rect)
        self.row_height = row_height
        self.items = list(items)
        self.selected = 0 if self.items else None
        self.top = 0             # The first row shown, when scrolled down.

    def visible_rows(self):
        return max(1, self.rect.height // self.row_height)

    def set_items(self, items, keep=None):
        """Show new items. keep: an item to stay selected, if it's still there."""
        self.items = list(items)
        if keep in self.items:
            self.selected = self.items.index(keep)
        elif not self.items:
            self.selected = None
        else:
            self.selected = min(self.selected or 0, len(self.items) - 1)
        self.top = min(self.top, max(0, len(self.items) - self.visible_rows()))
        self.show_selected()

    def selected_item(self):
        return None if self.selected is None else self.items[self.selected]

    def select(self, index):
        """Select one row (clamped to the list), and scroll so it can be seen."""
        if not self.items:
            return
        self.selected = max(0, min(len(self.items) - 1, index))
        self.show_selected()

    def show_selected(self):
        if self.selected is None:
            return
        if self.selected < self.top:
            self.top = self.selected
        elif self.selected >= self.top + self.visible_rows():
            self.top = self.selected - self.visible_rows() + 1

    def scroll(self, rows):
        """Move the view by some rows (+ = down), without changing the selection."""
        last_top = max(0, len(self.items) - self.visible_rows())
        self.top = max(0, min(last_top, self.top + rows))

    def row_at(self, position):
        """The index of the row at this (x, y), or None."""
        if not self.rect.collidepoint(position):
            return None
        index = self.top + (position[1] - self.rect.y) // self.row_height
        return index if index < len(self.items) else None

    def handle(self, event):
        if not self.items:
            return None
        before = self.selected
        if event.type == pygame.KEYDOWN:
            moves = {pygame.K_UP: -1, pygame.K_DOWN: +1,
                     pygame.K_PAGEUP: -self.visible_rows(),
                     pygame.K_PAGEDOWN: +self.visible_rows()}
            if event.key in moves:
                self.select(self.selected + moves[event.key])
            elif event.key == pygame.K_HOME:
                self.select(0)
            elif event.key == pygame.K_END:
                self.select(len(self.items) - 1)
            elif event.key == pygame.K_RETURN:
                return "activate"
        elif event.type == pygame.MOUSEWHEEL:
            self.scroll(-event.y)                # Wheel up (y > 0) shows earlier rows.
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            index = self.row_at(event.pos)
            if index is not None:
                if index == before:
                    return "activate"
                self.select(index)
        return "select" if self.selected != before else None

    def draw(self, surface, fonts, mouse=(-1, -1)):
        pygame.draw.rect(surface, BOX_COLOR, self.rect, border_radius=4)
        pygame.draw.rect(surface, BOX_EDGE_COLOR, self.rect, width=1, border_radius=4)
        if not self.items:
            empty = fonts["label"].render("Nothing here yet.", True, DISABLED_TEXT_COLOR)
            surface.blit(empty, empty.get_rect(center=self.rect.center))
            return
        hovered = self.row_at(mouse)
        shown = self.items[self.top:self.top + self.visible_rows()]
        for offset, (title, detail) in enumerate(shown):
            index = self.top + offset
            row = pygame.Rect(self.rect.x + 2, self.rect.y + offset * self.row_height,
                              self.rect.width - 12, self.row_height)
            if index == self.selected:
                pygame.draw.rect(surface, CHOICE_HOVER_COLOR, row, border_radius=4)
                pygame.draw.rect(surface, GOOD_COLOR, (row.x, row.y + 6, 3, row.height - 12))
            elif index == hovered:
                pygame.draw.rect(surface, CHOICE_COLOR, row, border_radius=4)
            title_image = fonts["value"].render(title, True, VALUE_COLOR)
            surface.blit(title_image, (row.x + 12, row.y + 5))
            if detail:
                detail_image = fonts["header"].render(detail, True, LABEL_COLOR)
                surface.blit(detail_image,
                             (row.x + 12, row.bottom - detail_image.get_height() - 5))
        # A scrollbar, only when there's more than fits: its size shows how much is visible.
        hidden = len(self.items) - self.visible_rows()
        if hidden > 0:
            track = self.rect.height - 8
            size = max(16, track * self.visible_rows() / len(self.items))
            y = self.rect.y + 4 + (track - size) * self.top / hidden
            pygame.draw.rect(surface, SCROLLBAR_COLOR, (self.rect.right - 8, y, 4, size),
                             border_radius=2)


# --- ValueEditor -------------------------------------------------------------------------------

MODES = ["default", "fixed", "range"]


class ValueEditor:
    """One start setting (a Field from fields.py) for a stage: left at its default, set to a
    fixed value, or a random range from low to high.

    Its value is exactly what a Stage keeps: None (default), a number, or a (low, high)
    pair. Everything comes from the Field (limits, step, unit), so a new setting like wind
    gets an editor without any new code here.
    """

    def __init__(self, field, value=None, rect=None):
        self.field = field
        self.rect = pygame.Rect(rect) if rect else pygame.Rect(0, 0, 560, 30)
        self.value = tuple(value) if isinstance(value, list) else value
        self.buttons = []        # Rebuilt by every draw().

    @property
    def mode(self):
        if self.value is None:
            return "default"
        return "range" if isinstance(self.value, tuple) else "fixed"

    def default(self):
        return getattr(StartSettings(), self.field.name)

    def _clamp(self, number):
        # round() removes float dust (0.1 + 0.2), float() keeps whole-number limits floats.
        return float(round(min(self.field.high, max(self.field.low, number)), 2))

    def next_mode(self):
        """default -> fixed (at the default) -> range (from that value) -> default."""
        if self.mode == "default":
            self.value = self._clamp(self.default())
        elif self.mode == "fixed":
            self.value = (self.value, self.value)
        else:
            self.value = None

    def change(self, part, direction):
        """Step one part ("value", "low" or "high") up (+1) or down (-1), within the limits.
        A range always keeps low <= high: pushing one end past the other moves both."""
        step = direction * self.field.step
        if self.mode == "fixed" and part == "value":
            self.value = self._clamp(self.value + step)
        elif self.mode == "range" and part in ("low", "high"):
            low, high = self.value
            if part == "low":
                low = self._clamp(low + step)
                high = max(high, low)
            else:
                high = self._clamp(high + step)
                low = min(low, high)
            self.value = (low, high)

    def click(self, position):
        """Handle a click on one of its buttons. Returns True if it hit one."""
        action = hit(self.buttons, position)
        if action is None:
            return False
        if action == "mode":
            self.next_mode()
        else:
            self.change(*action)
        return True

    def draw(self, surface, fonts, mouse=(-1, -1)):
        """Label, a mode chip, then the value: faded default, one stepper, or two."""
        self.buttons = []
        x, middle = self.rect.x, self.rect.centery
        label = fonts["label"].render(self.field.label, True, LABEL_COLOR)
        surface.blit(label, label.get_rect(midleft=(x, middle)))

        chip = pygame.Rect(x + 110, middle - 11, 70, 22)
        small_button(surface, fonts, chip, self.mode.upper(), mouse,
                     GOOD_COLOR if self.mode == "range" else None)
        self.buttons.append(Button(chip, "mode"))

        left = chip.right + 14
        if self.mode == "default":
            text = f"{self.field.show(self.default())}  (default)"
            image = fonts["value"].render(text, True, DISABLED_TEXT_COLOR)
            surface.blit(image, image.get_rect(midleft=(left, middle)))
        elif self.mode == "fixed":
            self._stepper(surface, fonts, left, middle, "value", self.value, mouse)
        else:
            right = self._stepper(surface, fonts, left, middle, "low", self.value[0], mouse)
            to = fonts["label"].render("to", True, LABEL_COLOR)
            surface.blit(to, to.get_rect(midleft=(right + 8, middle)))
            self._stepper(surface, fonts, right + 16 + to.get_width(), middle, "high",
                          self.value[1], mouse)

    def _stepper(self, surface, fonts, x, middle, part, number, mouse):
        """Two arrows with the number between them, starting at x. Returns where it ends."""
        less = pygame.Rect(x, middle - 9, 18, 18)
        more = less.move(18 + 100, 0)      # 100 pixels for the number between the arrows.
        arrow_button(surface, less, -1, mouse)
        arrow_button(surface, more, +1, mouse)
        self.buttons += [Button(less, (part, -1)), Button(more, (part, +1))]
        image = fonts["value"].render(self.field.show(number), True, VALUE_COLOR)
        surface.blit(image, image.get_rect(center=((less.right + more.left) / 2, middle)))
        return more.right
