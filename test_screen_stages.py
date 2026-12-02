"""Automated checks for the Stages screen: looking, making, saving, renaming and deleting.

Each test gets the screen working in its own empty folder (tmp_path), so your real stages/
folder is never touched.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

from main import make_app
from scene import HEIGHT, WIDTH
from screen_stages import StagesScreen
from stage_store import list_stages, load_stage, save_stage
from stages import BUILTIN_STAGES, Stage


@pytest.fixture
def screen(tmp_path):
    pygame.init()
    app = make_app()
    save_stage(Stage("Canyon", {"height": (40, 90), "gravity": 5.0}), tmp_path)
    app.add("stages", StagesScreen(app, tmp_path))
    app.show("stages")
    return app.current


def draw(screen):
    screen.app.frame([], pygame.Surface((WIDTH, HEIGHT)))   # Lays out the buttons.


def key(k, text=""):
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=text, mod=0, scancode=0)


def click(position):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=position, button=1)


def press(screen, action):
    """Click one of the screen's buttons (NEW, COPY, DELETE, SAVE), as drawn."""
    draw(screen)
    button = next(b for b in screen.buttons if b.action == action)
    screen.handle(click(button.rect.center))


def pick(screen, name):
    screen.choose(screen.names.index(name))


# --- Looking --------------------------------------------------------------------------------

def test_every_stage_is_listed_built_in_first(screen):
    assert screen.names == list(BUILTIN_STAGES) + ["Canyon"]
    assert screen.draft.name == "Gentle"


def test_choosing_a_stage_shows_its_settings(screen):
    pick(screen, "Canyon")
    assert screen.draft.values() == {"height": (40, 90), "gravity": 5.0}
    assert not screen.draft.changed()


def test_a_built_in_stage_cant_be_changed_saved_or_deleted(screen, tmp_path):
    pick(screen, "Worlds")
    draw(screen)
    chip = screen.draft.editors[0].buttons[0].rect.center
    screen.handle(click(chip))                       # Clicking its settings does nothing.
    assert screen.draft.values() == BUILTIN_STAGES["Worlds"].values
    assert not screen.save() and list_stages(tmp_path) == ["Canyon"]
    assert "COPY it" in screen.message               # It says how to make your own.
    assert not next(b for b in screen.buttons if b.action == "delete").enabled


# --- Making and saving ----------------------------------------------------------------------

def test_a_new_stage_is_saved_with_its_settings(screen, tmp_path):
    press(screen, "new")
    assert screen.draft.name == "my-stage" and screen.draft.name_box.focused
    screen.draft.editors[0].next_mode()             # Altitude: fixed, at the default.
    press(screen, "save")
    saved = load_stage("my-stage", tmp_path)
    assert saved.values == {"height": screen.draft.editors[0].default()}
    assert screen.draft.name == "my-stage" and not screen.draft.changed()


def test_new_names_dont_clash_with_saved_ones(screen):
    screen.new()
    screen.save()
    screen.new()
    assert screen.draft.name == "my-stage-2"


def test_a_copy_has_the_same_settings_and_a_new_name(screen, tmp_path):
    pick(screen, "Worlds")
    press(screen, "copy")
    press(screen, "save")
    assert load_stage("Worlds-copy", tmp_path).values == BUILTIN_STAGES["Worlds"].values


def test_typing_a_name_and_pressing_enter_saves(screen, tmp_path):
    screen.new()
    screen.draft.name_box.text = ""
    for character in "Ridge 1":                     # The space can't be typed.
        screen.handle(key(pygame.K_a, character))
    screen.handle(key(pygame.K_RETURN))
    assert "Ridge1" in list_stages(tmp_path)


def test_saving_under_a_new_name_moves_the_stage(screen, tmp_path):
    pick(screen, "Canyon")
    screen.draft.name_box.text = "Gorge"
    assert screen.save()
    assert list_stages(tmp_path) == ["Gorge"]
    assert load_stage("Gorge", tmp_path).values == {"height": (40, 90), "gravity": 5.0}


@pytest.mark.parametrize("name, problem", [("Canyon", "already"), ("Gentle", "built-in"),
                                           ("", "Stage names"), ("-x", "Stage names")])
def test_a_stage_isnt_saved_under_a_name_it_cant_have(screen, tmp_path, name, problem):
    screen.new()
    screen.draft.name_box.text = name
    assert not screen.save()
    assert problem in screen.message and list_stages(tmp_path) == ["Canyon"]


# --- Nothing lost by accident ---------------------------------------------------------------

def test_leaving_unsaved_changes_takes_a_second_press(screen):
    pick(screen, "Canyon")
    screen.draft.editors[2].next_mode()
    pick(screen, "Mars")
    assert screen.draft.name == "Canyon" and "Unsaved" in screen.message
    pick(screen, "Mars")
    assert screen.draft.name == "Mars"


def test_without_changes_one_press_is_enough(screen):
    pick(screen, "Canyon")
    pick(screen, "Mars")
    assert screen.draft.name == "Mars"


def test_esc_with_unsaved_changes_takes_a_second_press(screen):
    screen.new()
    screen.handle(key(pygame.K_ESCAPE))             # First Esc: stop typing in the name box.
    screen.handle(key(pygame.K_ESCAPE))
    assert screen.app.current is screen
    screen.handle(key(pygame.K_ESCAPE))
    assert screen.app.current is screen.app.screens["home"]


def test_the_arrow_keys_follow_the_same_rule(screen):
    pick(screen, "Canyon")                          # The last one in the list.
    screen.draft.editors[2].next_mode()
    screen.handle(key(pygame.K_UP))
    assert screen.draft.name == "Canyon"
    screen.handle(key(pygame.K_UP))
    assert screen.draft.name == "Worlds" and screen.list.selected == screen.names.index("Worlds")


def test_deleting_takes_a_second_press(screen, tmp_path):
    pick(screen, "Canyon")
    press(screen, "delete")
    assert list_stages(tmp_path) == ["Canyon"] and "again" in screen.message
    press(screen, "delete")
    assert list_stages(tmp_path) == []
    assert screen.draft.name == "Worlds"             # The one before it.


# --- The preview ----------------------------------------------------------------------------

def test_the_preview_holds_still_until_something_changes(screen):
    first = screen.preview()
    draw(screen)
    assert screen.preview() is first                  # Not drawn again: no flicker.
    pick(screen, "Anywhere")
    assert screen.preview() != first                  # Another stage: other starts.


def test_the_preview_follows_the_settings_as_they_change(screen):
    pick(screen, "Canyon")
    screen.preview()                                  # Shown once, as it was...
    screen.draft.editors[1].next_mode()               # ...then From pad: fixed, at the
    screen.draft.editors[1].change("value", +1)       # default -15 m, and one step on.
    x = screen.draft.editors[1].value
    assert x == -14
    assert all(start.x == x for start in screen.preview())


def test_new_samples_shows_other_starts_of_the_same_stage(screen):
    pick(screen, "Canyon")
    before = screen.preview()
    press(screen, "resample")
    after = screen.preview()
    assert after != before
    assert all(40 <= start.height <= 90 for start in after)


def test_doing_something_else_disarms_delete(screen, tmp_path):
    pick(screen, "Canyon")
    press(screen, "delete")
    press(screen, "copy")
    pick(screen, "Canyon"), pick(screen, "Canyon")  # Back (dropping the copy)...
    press(screen, "delete")                         # ...and DELETE needs two presses again.
    assert list_stages(tmp_path) == ["Canyon"]
