"""Automated checks for the screens: moving between them, and the Home screen's choices.

They draw into an off-screen picture (no window), and feed the screens made-up events, as
if a player had pressed keys or clicked.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

from main import make_app
from scene import HEIGHT, WIDTH
from screen_home import CHOICES
from screens import Screen
from ui_kit import Button, hit


@pytest.fixture
def app():
    pygame.init()
    return make_app()


@pytest.fixture
def surface():
    return pygame.Surface((WIDTH, HEIGHT))


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="", scancode=0)


def click(position):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=position, button=1)


def choice_center(app, name):
    """Where the Home screen drew the choice that opens `name`."""
    index = [choice[0] for choice in CHOICES].index(name)
    return next(b.rect.center for b in app.screens["home"].buttons if b.action == index)


# --- Moving between screens ------------------------------------------------------------------

def test_the_game_opens_on_home(app):
    assert app.current is app.screens["home"]


def test_enter_on_home_opens_fly_and_esc_comes_back(app, surface):
    app.frame([key(pygame.K_RETURN)], surface)
    assert app.current is app.screens["flight"]
    app.frame([key(pygame.K_ESCAPE)], surface)
    assert app.current is app.screens["home"] and app.running


def test_esc_on_home_quits(app, surface):
    app.frame([key(pygame.K_ESCAPE)], surface)
    assert not app.running


def test_closing_the_window_quits_from_any_screen(app, surface):
    app.show("flight")
    app.frame([pygame.event.Event(pygame.QUIT)], surface)
    assert not app.running


def test_clicking_fly_opens_it(app, surface):
    app.frame([], surface)                      # Draw once, so the buttons exist.
    app.frame([click(choice_center(app, "flight"))], surface)
    assert app.current is app.screens["flight"]


def test_events_after_a_change_go_to_the_new_screen(app, surface):
    # Enter opens Fly; the Space in the same frame then starts the flight.
    app.frame([key(pygame.K_RETURN), key(pygame.K_SPACE)], surface)
    assert app.screens["flight"].state == "flying"


def test_fly_always_opens_on_its_menu_and_keeps_the_settings(app, surface):
    flight = app.screens["flight"]
    app.frame([key(pygame.K_RETURN), key(pygame.K_RIGHT), key(pygame.K_SPACE)], surface)
    height = flight.menu.settings.height
    assert flight.state == "flying"
    app.frame([key(pygame.K_ESCAPE), key(pygame.K_RETURN)], surface)   # Home, then Fly again.
    assert flight.state == "menu" and flight.menu.settings.height == height


# --- Choices that aren't built yet -----------------------------------------------------------

def test_choices_without_a_screen_cant_be_opened(app, surface):
    del app.screens["lab"]                            # As it was before step 30.
    app.frame([], surface)
    for name in ("lab",):
        app.frame([click(choice_center(app, name))], surface)
        assert app.current is app.screens["home"]


def test_the_arrow_keys_skip_choices_that_cant_be_opened(app, surface):
    del app.screens["lab"]                            # As it was before step 30.
    # Fly, Pilots and Stages are built; the Training Lab, right after Fly, isn't yet.
    app.frame([key(pygame.K_DOWN)], surface)
    assert CHOICES[app.screens["home"].selected][0] == "pilots"
    app.frame([key(pygame.K_UP), key(pygame.K_UP)], surface)
    assert CHOICES[app.screens["home"].selected][0] == "stages"


def test_adding_a_screen_brings_its_choice_to_life(app, surface):
    del app.screens["lab"]                            # As it was before step 30...
    app.add("lab", Screen(app))                       # ...then any screen called "lab".
    app.frame([key(pygame.K_DOWN)], surface)
    assert CHOICES[app.screens["home"].selected][0] == "lab"
    app.frame([key(pygame.K_RETURN)], surface)
    assert app.current is app.screens["lab"]


# --- Buttons ---------------------------------------------------------------------------------

def test_a_click_hits_the_first_enabled_button_under_it():
    under = pygame.Rect(0, 0, 100, 100)
    buttons = [Button(under, "off", enabled=False), Button(under, "first"),
               Button(under, "second")]
    assert hit(buttons, (50, 50)) == "first"
    assert hit(buttons, (150, 50)) is None
