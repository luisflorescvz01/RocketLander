"""Automated checks for the settings list in fields.py and the stages in stages.py."""

import dataclasses
import json

import numpy as np
import pytest

from sim.fields import FIELDS, FIELDS_BY_NAME
from sim.physics import StartSettings
from ai.rocket_env import RocketLanderEnv
from sim.stages import BUILTIN_STAGES, FixedStart, Stage


def rng(seed=0):
    """A seeded random generator, the same kind the environment uses."""
    return np.random.default_rng(seed)


# --- Every setting is defined once --------------------------------------------------------

def test_every_start_setting_has_exactly_one_field():
    # Adding a setting (like wind) to StartSettings without a Field fails here, as a reminder.
    settings = [f.name for f in dataclasses.fields(StartSettings)]
    assert sorted(field.name for field in FIELDS) == sorted(settings)


def test_every_default_is_within_its_fields_limits():
    defaults = StartSettings()
    for field in FIELDS:
        assert field.low <= getattr(defaults, field.name) <= field.high, field.name


# --- Drawing starts from a stage -----------------------------------------------------------

def test_an_empty_stage_starts_with_the_defaults():
    assert Stage("Plain").sample(rng()) == StartSettings()


def test_fixed_values_are_used_as_they_are():
    settings = Stage("Moon", {"gravity": 1.62, "height": 60}).sample(rng())
    assert settings.gravity == 1.62
    assert settings.height == 60
    assert settings.x == StartSettings().x          # Left out: the default.


def test_ranged_values_stay_inside_their_range_and_vary():
    stage = Stage("Wide", {"x": (-20, 20), "angle": (-10, 5)})
    generator = rng(1)
    starts = [stage.sample(generator) for _ in range(200)]
    assert all(-20 <= s.x <= 20 and -10 <= s.angle <= 5 for s in starts)
    assert len({s.x for s in starts}) == 200          # A new value every time.
    assert min(s.x for s in starts) < -15 and max(s.x for s in starts) > 15   # Spread out.


def test_the_same_seed_gives_the_same_series_of_starts():
    stage = BUILTIN_STAGES["Anywhere"]
    first, second = rng(42), rng(42)
    assert [stage.sample(first) for _ in range(5)] == [stage.sample(second) for _ in range(5)]


def test_sampled_values_are_floats():
    settings = Stage("Whole numbers", {"height": 50, "x": (-3, 3)}).sample(rng())
    assert isinstance(settings.height, float) and isinstance(settings.x, float)


# --- Refusing stages that make no sense ----------------------------------------------------

def test_an_unknown_setting_is_refused():
    with pytest.raises(ValueError, match="wind"):
        Stage("Windy", {"wind": 5})


def test_a_backwards_range_is_refused():
    with pytest.raises(ValueError, match="backwards"):
        Stage("Odd", {"height": (60, 20)})


@pytest.mark.parametrize("value", [500, (5, 50), (50, 200)])
def test_values_outside_the_settings_limits_are_refused(value):
    with pytest.raises(ValueError, match="within"):
        Stage("Too much", {"height": value})


def test_every_builtin_stage_is_valid_and_named_after_its_key():
    for name, stage in BUILTIN_STAGES.items():
        assert stage.name == name
        stage.sample(rng())                            # Builds a valid StartSettings.


# --- Saving and loading ---------------------------------------------------------------------

def test_a_stage_survives_a_trip_through_json():
    stage = BUILTIN_STAGES["Anywhere"]
    text = json.dumps(stage.to_dict())                 # What a file would contain.
    again = Stage.from_dict(json.loads(text))
    assert again == stage
    assert again.sample(rng(3)) == stage.sample(rng(3))


def test_an_unknown_file_format_is_refused():
    data = BUILTIN_STAGES["Gentle"].to_dict()
    data["format"] = 99
    with pytest.raises(ValueError, match="format"):
        Stage.from_dict(data)


# --- Fixed starts and the environment ------------------------------------------------------

def test_a_fixed_start_ignores_the_menus_limits():
    start = StartSettings(height=0.3)                  # Below the menu's 10 m minimum.
    assert FixedStart(start).sample(rng()) == start
    assert FIELDS_BY_NAME["height"].low > 0.3


def test_the_environment_draws_each_start_from_its_stage():
    env = RocketLanderEnv(BUILTIN_STAGES["Gentle"])
    env.reset(seed=5)
    starts = [env.rocket.settings]
    for _ in range(9):
        env.reset()                                    # No seed: the generator moves on.
        starts.append(env.rocket.settings)
    assert len({s.x for s in starts}) == 10            # Ten different starts...
    assert all(30 <= s.height <= 50 and -10 <= s.x <= 10 for s in starts)   # ...all in range.


def test_the_environment_repeats_its_starts_with_the_same_seed():
    def starts(seed):
        env = RocketLanderEnv(BUILTIN_STAGES["Anywhere"])
        env.reset(seed=seed)
        result = [env.rocket.settings]
        for _ in range(4):
            env.reset()
            result.append(env.rocket.settings)
        return result

    assert starts(8) == starts(8)
    assert starts(8) != starts(9)


def test_the_environment_starts_where_the_stage_says():
    env = RocketLanderEnv(Stage("Exact", {"height": 25, "x": 4, "gravity": 3.71}))
    env.reset(seed=0)
    assert env.rocket.clearance() == pytest.approx(25)
    assert env.rocket.x == 4 and env.rocket.gravity == 3.71


# --- Stages that change the world -----------------------------------------------------------------

def test_the_worlds_stage_changes_gravity_between_moon_and_earth():
    rng = np.random.default_rng(0)
    gravities = [BUILTIN_STAGES["Worlds"].sample(rng).gravity for _ in range(200)]
    assert 1.62 <= min(gravities) and max(gravities) <= 9.81
    assert max(gravities) - min(gravities) > 7       # Really spread out, not one world.


def test_the_environment_shows_the_pilot_its_world():
    env = RocketLanderEnv(BUILTIN_STAGES["Worlds"])
    seen = set()
    for seed in range(5):
        observation, _ = env.reset(seed=seed)
        seen.add(round(float(observation[env.feature_names.index("gravity")]), 3))
    assert len(seen) == 5                             # A different gravity every episode.
