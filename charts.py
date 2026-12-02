"""Line charts drawn with pygame: one or more series of (x, y) points over a shared x axis.

Used by the Pilots screen (a pilot's checkpoint tests) and, later, the Training Lab (live
progress). The math (which pixel a value goes to, where the tick marks go) is in plain
functions, tested without a window; draw_chart() only paints what they work out.
"""

import math
from dataclasses import dataclass, field

import pygame

from hud import HEADER_COLOR, LABEL_COLOR, PANEL_EDGE_COLOR

PLOT_COLOR = (255, 255, 255)
GRIDLINE_COLOR = (230, 236, 239)
LEFT_ROOM = 44               # Pixels left of the plot for the y labels...
BOTTOM_ROOM = 20             # ...and below it for the x labels.


@dataclass
class Series:
    """One line on a chart: its points (x, y), in the order they happened."""
    points: list
    color: tuple
    label: str = ""


@dataclass
class Marker:
    """A thin vertical line at one x, like "the network that was kept"."""
    x: float
    color: tuple
    label: str = ""


@dataclass
class Axes:
    """What the chart covers: x from x_low to x_high, y from y_low to y_high."""
    x_low: float
    x_high: float
    y_low: float
    y_high: float
    y_ticks: list = field(default_factory=list)


def scale(value, low, high, start, end):
    """Where `value` falls between `start` and `end`, as it falls between `low` and `high`.
    If low == high (a single point), it goes in the middle."""
    if high == low:
        return (start + end) / 2
    return start + (value - low) * (end - start) / (high - low)


def x_span(series):
    """The smallest and largest x over all the series, or (0, 1) when there are no points."""
    xs = [x for one in series for x, _ in one.points]
    return (min(xs), max(xs)) if xs else (0, 1)


def to_pixels(points, plot, axes):
    """Each (x, y) as a pixel (px, py) inside the plot rectangle: y grows upward."""
    return [(scale(x, axes.x_low, axes.x_high, plot.left, plot.right),
             scale(y, axes.y_low, axes.y_high, plot.bottom, plot.top)) for x, y in points]


def x_ticks(low, high, count=6):
    """About `count` round values between low and high for the x labels: 1, 2 or 5 times a
    power of ten apart, like 250k, 500k, 750k."""
    if high <= low:
        return [low]
    rough = (high - low) / count
    power = 10 ** math.floor(math.log10(rough))      # 0.1, 1, 10, 1000...: rough's scale.
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= rough)
    first = -(-low // step) * step                   # The first multiple of step >= low.
    # How many steps fit, with a hair of tolerance: in floating point, 1 // 0.2 is 4.0, not
    # 5 (0.2 can't be stored exactly), which would lose the last tick.
    steps = math.floor((high - first) / step + 1e-9)
    # round(): stepping by 0.2 in floating point drifts (0.6000000000000001).
    return [round(first + i * step, 10) for i in range(steps + 1)]


def value_axis(values, count=4, fallback=(0, 1)):
    """A y axis for these values: (low, high, ticks), with low and high on round ticks
    that cover every value, like -300 to 200 in steps of 100. `fallback` when there are no
    values; a single value gets a little room around it."""
    values = list(values)
    if not values:
        low, high = fallback
        return low, high, [low, high]
    low, high = min(values), max(values)
    if high == low:
        room = max(1.0, abs(low) * 0.1)
        low, high = low - room, high + room
    ticks = x_ticks(low, high, count)
    step = ticks[1] - ticks[0] if len(ticks) > 1 else high - low
    bottom = -(-low // step) * step
    bottom = bottom - step if bottom > low else bottom      # Round down to a tick...
    top = (high // step) * step
    top = top + step if top < high else top                  # ...and up to a tick.
    count = round((top - bottom) / step)
    return bottom, top, [round(bottom + i * step, 10) for i in range(count + 1)]


def steps_text(steps):
    """A step count, short: 950, 12k, 1.5M, 2M."""
    if steps >= 1_000_000:
        # One decimal, without a trailing ".0": 1.5M, but 2M rather than 2.0M.
        return f"{steps / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"
    if steps >= 1000:
        return f"{steps / 1000:.0f}k"
    return f"{steps:.0f}"


def plot_area(rect):
    """The part of the chart's rectangle the lines go in (the rest holds the labels)."""
    rect = pygame.Rect(rect)
    return pygame.Rect(rect.left + LEFT_ROOM, rect.top + 4, rect.width - LEFT_ROOM - 4,
                       rect.height - BOTTOM_ROOM - 4)


def draw_chart(surface, fonts, rect, series, axes, y_text=str, x_text=steps_text,
               markers=()):
    """A chart: gridlines at the y ticks, the series' lines with a dot per point, the
    markers, and labels for both axes."""
    plot = plot_area(rect)
    pygame.draw.rect(surface, PLOT_COLOR, plot)
    for tick in axes.y_ticks:
        _, y = to_pixels([(axes.x_low, tick)], plot, axes)[0]
        pygame.draw.line(surface, GRIDLINE_COLOR, (plot.left, y), (plot.right, y))
        label = fonts["header"].render(y_text(tick), True, HEADER_COLOR)
        surface.blit(label, label.get_rect(midright=(plot.left - 6, y)))
    has_points = any(one.points for one in series)
    for tick in x_ticks(axes.x_low, axes.x_high) if has_points else []:
        x, _ = to_pixels([(tick, axes.y_low)], plot, axes)[0]
        label = fonts["header"].render(x_text(tick), True, HEADER_COLOR)
        surface.blit(label, label.get_rect(midtop=(x, plot.bottom + 3)))
    for marker in markers:
        x, _ = to_pixels([(marker.x, axes.y_low)], plot, axes)[0]
        pygame.draw.line(surface, marker.color, (x, plot.top), (x, plot.bottom), 1)
        if marker.label:
            label = fonts["header"].render(marker.label, True, marker.color)
            surface.blit(label, label.get_rect(topright=(x - 3, plot.top + 2)))
    for one in series:
        pixels = to_pixels(one.points, plot, axes)
        if len(pixels) > 1:
            pygame.draw.lines(surface, one.color, False, pixels, 2)
        for pixel in pixels:
            pygame.draw.circle(surface, one.color, pixel, 3)
    pygame.draw.rect(surface, PANEL_EDGE_COLOR, plot, 1)
    if not has_points:
        empty = fonts["label"].render("No tests recorded.", True, LABEL_COLOR)
        surface.blit(empty, empty.get_rect(center=plot.center))
