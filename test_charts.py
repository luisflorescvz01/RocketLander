"""Automated checks for charts.py: where values land on a chart, and its labels."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

from charts import (
    Axes, Marker, Series, draw_chart, plot_area, scale, steps_text, to_pixels, value_axis,
    x_span, x_ticks,
)
from hud import load_fonts


def test_scale_maps_one_range_onto_another():
    assert scale(5, 0, 10, 100, 200) == 150
    assert scale(0, 0, 10, 300, 100) == 300           # Reversed: y grows downward on screen.
    assert scale(7, 7, 7, 0, 100) == 50               # One point: in the middle.


def test_higher_values_are_drawn_higher_up():
    plot = pygame.Rect(0, 0, 100, 100)
    axes = Axes(0, 10, 0, 1)
    (x0, low), (x1, high) = to_pixels([(0, 0), (10, 1)], plot, axes)
    assert (x0, low) == (0, 100) and (x1, high) == (100, 0)


def test_the_x_span_covers_every_series():
    series = [Series([(5, 0), (9, 1)], (0, 0, 0)), Series([(2, 0)], (0, 0, 0))]
    assert x_span(series) == (2, 9)
    assert x_span([Series([], (0, 0, 0))]) == (0, 1)


@pytest.mark.parametrize("low, high, expected", [
    (0, 1_000_000, [0, 200_000, 400_000, 600_000, 800_000, 1_000_000]),
    (958_464, 1_966_080, [1_000_000, 1_200_000, 1_400_000, 1_600_000, 1_800_000]),
    (0, 7, [0, 2, 4, 6]),
    (3, 3, [3]),
])
def test_x_ticks_are_round_numbers_inside_the_range(low, high, expected):
    assert x_ticks(low, high) == expected


@pytest.mark.parametrize("steps, text", [(950, "950"), (12_288, "12k"), (1_500_000, "1.5M"),
                                         (2_000_000, "2M"), (1_966_080, "2M")])
def test_step_counts_are_short(steps, text):
    assert steps_text(steps) == text


def test_a_chart_draws_its_line_where_the_points_are():
    pygame.init()
    fonts = load_fonts()
    surface = pygame.Surface((400, 300))
    rect = pygame.Rect(0, 0, 400, 300)
    axes = Axes(0, 10, 0, 1, [0, 0.5, 1])
    series = [Series([(0, 0.0), (10, 1.0)], (255, 0, 0))]
    draw_chart(surface, fonts, rect, series, axes, markers=[Marker(5, (0, 0, 255), "kept")])
    plot = plot_area(rect)
    middle = to_pixels([(5, 0.5)], plot, axes)[0]
    assert surface.get_at((round(middle[0]) + 1, round(middle[1]))) [:3] in [(255, 0, 0),
                                                                            (0, 0, 255)]


def test_an_empty_chart_still_draws():
    pygame.init()
    draw_chart(pygame.Surface((400, 300)), load_fonts(), (0, 0, 400, 300),
               [Series([], (0, 0, 0))], Axes(0, 1, 0, 1, [0, 1]))


@pytest.mark.parametrize("values, expected", [
    ([-234.8, 157.4], (-300, 200, [-300, -200, -100, 0, 100, 200])),   # Rewards.
    ([12.3, 18.9], (12, 20, [12, 14, 16, 18, 20])),
    ([0.1, 0.65], (0, 0.8, [0, 0.2, 0.4, 0.6, 0.8])),                  # Small: no drift.
    ([150.0], (130, 170, [130, 140, 150, 160, 170])),                  # One value: room.
    ([], (-300, 200, [-300, 200])),                                    # None: the fallback.
])
def test_a_value_axis_covers_every_value_on_round_ticks(values, expected):
    assert value_axis(values, fallback=(-300, 200)) == expected


def test_small_ranges_get_small_ticks():
    assert x_ticks(0, 1) == [0, 0.2, 0.4, 0.6, 0.8, 1.0]
