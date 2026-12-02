"""Automated checks for the widgets in ui_kit.py: typing, picking from a list, and editing a
start setting as a default, a fixed value or a range."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import numpy as np
import pygame
import pytest

from fields import FIELDS, FIELDS_BY_NAME
from hud import load_fonts
from pilot_store import NAME_PATTERN
from stages import Stage
from ui_kit import ListView, TextInput, ValueEditor


@pytest.fixture(scope="module")
def fonts():
    pygame.init()
    return load_fonts()


def key(k, text=""):
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=text, mod=0, scancode=0)


def typed(text):
    return [key(pygame.K_a, character) for character in text]


def click(position):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=position, button=1)


# --- TextInput -------------------------------------------------------------------------------

NAME_CHARACTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"


def name_problem(text):
    return None if NAME_PATTERN.fullmatch(text) else "Letters, digits, - and _ only"


def name_box(**options):
    box = TextInput((0, 0, 200, 30), allowed=NAME_CHARACTERS, check=name_problem, **options)
    box.focused = True
    return box


def test_a_box_without_focus_ignores_typing():
    box = name_box()
    box.focused = False
    assert not box.handle(key(pygame.K_a, "a")) and box.text == ""


def test_typing_and_backspace():
    box = name_box()
    for event in typed("RL-02"):
        box.handle(event)
    box.handle(key(pygame.K_BACKSPACE))
    assert box.text == "RL-0"


def test_only_allowed_characters_can_be_typed():
    box = name_box()
    for event in typed("my pilot/2"):              # A space and a slash: not allowed.
        box.handle(event)
    assert box.text == "mypilot2"


def test_a_box_stops_at_its_maximum_length():
    box = name_box(max_length=4)
    for event in typed("abcdef"):
        box.handle(event)
    assert box.text == "abcd"


def test_keys_that_type_nothing_are_left_for_the_screen():
    box = name_box()
    assert not box.handle(key(pygame.K_RETURN, "\r"))      # The screen may use Enter.
    assert not box.handle(key(pygame.K_UP))


def test_the_check_says_whats_wrong():
    box = name_box(text="-dash-first")
    assert box.error() == "Letters, digits, - and _ only"
    box.text = "RL-01"
    assert box.error() is None


# --- ListView --------------------------------------------------------------------------------

def make_list(count=10):
    # Room for 3 rows of 40 pixels.
    return ListView((0, 0, 300, 120), [(f"pilot {i}", "") for i in range(count)], row_height=40)


def test_arrow_keys_move_and_the_view_follows():
    rows = make_list()
    for _ in range(4):
        assert rows.handle(key(pygame.K_DOWN)) == "select"
    assert rows.selected == 4 and rows.top == 2              # Rows 2-4 are visible.
    rows.handle(key(pygame.K_UP)), rows.handle(key(pygame.K_UP)), rows.handle(key(pygame.K_UP))
    assert rows.selected == 1 and rows.top == 1


def test_the_selection_stops_at_the_ends():
    rows = make_list()
    assert rows.handle(key(pygame.K_UP)) is None
    rows.handle(key(pygame.K_END))
    assert rows.selected == 9 and rows.top == 7
    assert rows.handle(key(pygame.K_DOWN)) is None
    rows.handle(key(pygame.K_PAGEUP))
    assert rows.selected == 6
    rows.handle(key(pygame.K_HOME))
    assert rows.selected == 0 and rows.top == 0


def test_a_click_selects_and_a_second_click_activates():
    rows = make_list()
    assert rows.handle(click((50, 45))) == "select" and rows.selected == 1
    assert rows.handle(click((50, 45))) == "activate"
    assert rows.handle(key(pygame.K_RETURN)) == "activate"


def test_clicks_below_the_last_item_or_outside_do_nothing():
    rows = make_list(count=2)
    assert rows.handle(click((50, 100))) is None             # The empty third row.
    assert rows.handle(click((350, 10))) is None             # Outside the box.
    assert rows.selected == 0


def test_the_wheel_scrolls_the_view_but_keeps_the_selection():
    rows = make_list()
    rows.handle(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-5))    # Wheel down.
    assert rows.top == 5 and rows.selected == 0
    rows.handle(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-50))
    assert rows.top == 7                                     # No further than the end.
    assert rows.row_at((50, 5)) == 7                         # The top row on screen.


def test_new_items_keep_the_same_one_selected():
    rows = make_list()
    rows.select(3)
    kept = rows.selected_item()
    rows.set_items([("new", "")] + rows.items, keep=kept)
    assert rows.selected_item() == kept and rows.selected == 4


def test_an_empty_list_has_nothing_selected():
    rows = make_list(count=0)
    assert rows.selected_item() is None
    assert rows.handle(key(pygame.K_DOWN)) is None
    rows.set_items([("one", "")])
    assert rows.selected == 0


# --- ValueEditor -----------------------------------------------------------------------------

def test_the_mode_goes_default_then_fixed_then_range():
    editor = ValueEditor(FIELDS_BY_NAME["height"])
    assert editor.mode == "default" and editor.value is None
    editor.next_mode()
    assert editor.mode == "fixed" and editor.value == editor.default()
    editor.next_mode()
    assert editor.mode == "range" and editor.value == (editor.default(), editor.default())
    editor.next_mode()
    assert editor.mode == "default" and editor.value is None


def test_a_fixed_value_steps_and_stops_at_the_limits():
    editor = ValueEditor(FIELDS_BY_NAME["gravity"], 9.81)
    editor.change("value", +1)
    assert editor.value == 10.06                              # 9.81 + 0.25, no float dust.
    for _ in range(100):
        editor.change("value", +1)
    assert editor.value == 15.0


def test_a_range_keeps_low_at_or_below_high():
    editor = ValueEditor(FIELDS_BY_NAME["x"], (-5.0, 5.0))
    for _ in range(12):
        editor.change("low", +1)                              # Pushes past the high end...
    assert editor.value == (7.0, 7.0)                         # ...which moves along.
    for _ in range(3):
        editor.change("high", -1)
    assert editor.value == (4.0, 4.0)


def test_a_range_read_from_a_saved_stage_is_a_range():
    # JSON has no tuples: a saved range comes back as a list.
    assert ValueEditor(FIELDS_BY_NAME["x"], [-5, 5]).mode == "range"


def test_whatever_is_clicked_the_value_is_valid_for_a_stage():
    rng = np.random.default_rng(0)
    for field in FIELDS:
        editor = ValueEditor(field)
        for _ in range(300):
            action = rng.integers(5)
            if action == 0:
                editor.next_mode()
            else:
                part = ["value", "low", "high", "low"][action - 1]
                editor.change(part, int(rng.choice([-1, 1])))
            values = {} if editor.value is None else {field.name: editor.value}
            Stage("check", values)                            # Raises if it isn't valid.


def test_the_drawn_buttons_work(fonts):
    surface = pygame.Surface((800, 100))
    editor = ValueEditor(FIELDS_BY_NAME["vx"], rect=(10, 30, 560, 30))
    editor.draw(surface, fonts)
    chip = editor.buttons[0].rect.center
    assert editor.click(chip) and editor.mode == "fixed"
    editor.draw(surface, fonts)                               # Fixed: now there are arrows.
    more = next(b.rect.center for b in editor.buttons if b.action == ("value", +1))
    assert editor.click(more) and editor.value == editor.default() + 0.5
    assert not editor.click((5, 5))                           # Not on a button.


def test_every_widget_draws_without_trouble(fonts):
    surface = pygame.Surface((800, 400))
    box = name_box(text="RL-01")
    box.draw(surface, fonts)
    make_list().draw(surface, fonts, mouse=(10, 50))
    make_list(count=0).draw(surface, fonts)
    for value in (None, 30.0, (20.0, 80.0)):
        ValueEditor(FIELDS_BY_NAME["height"], value).draw(surface, fonts)
