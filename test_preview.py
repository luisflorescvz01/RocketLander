"""Automated checks for the stage preview: the starts it shows, and where it draws them."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

from fields import FIELDS, FIELDS_BY_NAME
from physics import PAD_X, ROCKET_HEIGHT, ROCKET_WIDTH, StartSettings
from preview import PICTURED, WORLD_TOP, PreviewMap, preview_starts, text_lines
from stages import BUILTIN_STAGES, Stage

# --- The starts ------------------------------------------------------------------------------

def test_the_preview_draws_its_starts_like_an_episode_does():
    stage = BUILTIN_STAGES["Anywhere"]
    starts = preview_starts(stage, count=50)
    assert len(starts) == 50
    for start in starts:
        for name, (low, high) in stage.values.items():
            assert low <= getattr(start, name) <= high


def test_the_same_seed_shows_the_same_starts_and_another_seed_others():
    stage = BUILTIN_STAGES["Anywhere"]
    assert preview_starts(stage, seed=3) == preview_starts(stage, seed=3)
    assert preview_starts(stage, seed=3) != preview_starts(stage, seed=4)


def test_settings_the_picture_cant_show_are_listed_as_text():
    stage = Stage("Test", {"fuel": (15, 30), "gravity": 3.71, "x": 5})
    lines = dict(text_lines(stage))
    assert lines == {"Fuel": "15 kg to 30 kg", "Gravity": "3.71 m/s²"}
    # Every setting is either in the picture or in the text, so a new one (like wind)
    # always shows up somewhere.
    shown = PICTURED | {field.name for field in FIELDS if field.label in lines}
    assert shown == {field.name for field in FIELDS}


def test_a_setting_left_at_its_default_says_so():
    assert dict(text_lines(Stage("Plain")))["Fuel"] == "30 kg (default)"


# --- Where they're drawn ---------------------------------------------------------------------

MAP = PreviewMap((100, 50, 300, 400))


def test_the_pad_is_in_the_middle_of_the_ground_line():
    assert MAP.to_screen(PAD_X, 0) == (MAP.rect.centerx, MAP.rect.bottom)


def test_the_same_scale_both_ways():
    x0, y0 = MAP.to_screen(0, 0)
    x1, y1 = MAP.to_screen(10, 10)
    assert x1 - x0 == pytest.approx(y0 - y1)          # 10 m is as long across as up.


def test_every_allowed_start_fits_in_the_map():
    x_field, height_field = FIELDS_BY_NAME["x"], FIELDS_BY_NAME["height"]
    angle_field = FIELDS_BY_NAME["angle"]
    for x in (x_field.low, x_field.high):
        for angle in (angle_field.low, angle_field.high):   # Leaning out, and leaning in.
            start = StartSettings(x=x, height=height_field.high, angle=angle)
            for cx, cy in MAP.ghost_corners(start):
                assert 0 <= cx <= MAP.rect.width and 0 <= cy <= MAP.rect.height
    assert WORLD_TOP > height_field.high + ROCKET_HEIGHT


def test_a_ghost_has_the_rockets_size_and_stands_on_its_start_height():
    corners = MAP.ghost_corners(StartSettings(x=0, height=20, angle=0))
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    assert max(xs) - min(xs) == pytest.approx(ROCKET_WIDTH * MAP.scale)
    assert max(ys) - min(ys) == pytest.approx(ROCKET_HEIGHT * MAP.scale)
    _, bottom = MAP.to_screen(0, 20)
    assert max(ys) == pytest.approx(bottom - MAP.rect.top)      # Lowest point at 20 m.


def test_a_tilt_to_the_right_leans_the_nose_right():
    upright = MAP.ghost_corners(StartSettings(x=0, height=20, angle=0))
    leaning = MAP.ghost_corners(StartSettings(x=0, height=20, angle=20))
    assert leaning[2][0] > upright[2][0]              # Corner 2 is at the nose.


def test_the_map_draws():
    pygame.init()
    surface = pygame.Surface((500, 500))
    MAP.draw(surface, preview_starts(BUILTIN_STAGES["Anywhere"]))
    assert surface.get_at(MAP.rect.center) != (0, 0, 0, 255)
