"""Stages: named ways for a flight to start, where each setting is fixed or a random range.

A pilot that always trains from the same start only learns that one start. A stage with
ranges gives a different start every episode, so the pilot has to learn to really fly.
No pygame here.
"""

import dataclasses
from dataclasses import dataclass, field

from sim.fields import FIELDS_BY_NAME
from sim.physics import StartSettings

STAGE_FORMAT = 1             # Bumped when the saved format changes, so old files can be read.


@dataclass
class Stage:
    """A name, plus a value for any start settings that differ from the defaults.

    Each value is either one number (always that) or a [low, high] pair (a random value
    between them, new for every episode). Settings left out keep their default.
    """
    name: str
    values: dict = field(default_factory=dict)   # Each Stage gets its own empty dict.

    def __post_init__(self):
        """Runs right after __init__: refuse values that make no sense, as early as possible."""
        for name, value in self.values.items():
            if name not in FIELDS_BY_NAME:
                raise ValueError(f"Stage {self.name!r}: unknown setting {name!r}")
            limits = FIELDS_BY_NAME[name]
            low, high = value if is_range(value) else (value, value)
            if low > high:
                raise ValueError(f"Stage {self.name!r}: {name} range {low}..{high} is backwards")
            if low < limits.low or high > limits.high:
                raise ValueError(f"Stage {self.name!r}: {name} must stay within "
                                 f"{limits.low}..{limits.high}, not {low}..{high}")

    def sample(self, rng):
        """One start drawn from this stage. rng is a random generator with .uniform(low, high),
        like the environment's np_random: the same seed always gives the same start."""
        chosen = {}
        for name, value in self.values.items():
            if is_range(value):
                chosen[name] = float(rng.uniform(value[0], value[1]))
            else:
                chosen[name] = float(value)
        return dataclasses.replace(StartSettings(), **chosen)

    def to_dict(self):
        """Plain data, ready to save as JSON."""
        values = {name: list(value) if is_range(value) else value
                  for name, value in self.values.items()}
        return {"format": STAGE_FORMAT, "name": self.name, "values": values}

    @classmethod
    def from_dict(cls, data):
        """The opposite of to_dict. A classmethod is called on the class: Stage.from_dict(...)."""
        if data.get("format") != STAGE_FORMAT:
            raise ValueError(f"Unsupported stage format: {data.get('format')}")
        values = {name: tuple(value) if is_range(value) else value
                  for name, value in data["values"].items()}
        return cls(data["name"], values)


def is_range(value):
    """True for a (low, high) pair, False for a single number."""
    return isinstance(value, (list, tuple))


@dataclass(frozen=True)
class FixedStart:
    """Always exactly these StartSettings, even outside the menu's limits (for tests and
    evaluation). It has the same sample() method as a Stage, so it can be used wherever a
    stage is: code that only calls .sample() doesn't care which one it got."""
    settings: StartSettings

    def sample(self, rng):
        return self.settings


# Stages that come with the game. More can be made (and later saved) by the player.
BUILTIN_STAGES = {
    stage.name: stage for stage in [
        Stage("Classic"),          # The game's default start, every time.
        Stage("Gentle", {
            "height": (30, 50), "x": (-10, 10), "vx": (-1, 1), "vy": (-2, 0)}),
        Stage("Anywhere", {
            "height": (20, 80), "x": (-30, 30), "vx": (-4, 4), "vy": (-8, 0),
            "angle": (-15, 15), "fuel": (15, 30)}),
        Stage("Mars", {
            "height": (30, 50), "x": (-10, 10), "vx": (-1, 1), "vy": (-2, 0),
            "gravity": 3.71}),
        Stage("Moon", {
            "height": (30, 50), "x": (-10, 10), "vx": (-1, 1), "vy": (-2, 0),
            "gravity": 1.62}),
        # Gentle starts on a different world every episode, from the Moon to Earth. A pilot
        # sees the gravity, but only learns what that number means if it changes in training.
        Stage("Worlds", {
            "height": (30, 50), "x": (-10, 10), "vx": (-1, 1), "vy": (-2, 0),
            "gravity": (1.62, 9.81)}),
    ]
}
