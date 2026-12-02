"""Automated checks for the Gymnasium environment in rocket_env.py. Run them with: pytest"""

import os
import subprocess
import sys
import warnings

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen (also on servers).

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from sim.physics import DT, DRY_MASS, MAX_THRUST, StartSettings
from game.scene import HEIGHT, WIDTH
from sim.stages import BUILTIN_STAGES
from ai.rocket_env import (
    DECISION_FRAMES, DEFAULT_FEATURES, FEATURES, MAX_DISTANCE, OBSERVATION_LIMIT, TIME_LIMIT,
    RocketLanderEnv,
    observe, to_controls,
)


def action(throttle, gimbal=0.0):
    """The action for a throttle of 0..1 (the env squeezes the throttle into -1..1)."""
    return np.array([2 * throttle - 1, gimbal], dtype=np.float32)


def run(env, pilot):
    """Step until the episode ends. pilot(env) -> action. Returns the last step's results."""
    while True:
        observation, reward, terminated, truncated, info = env.step(pilot(env))
        if terminated or truncated:
            return observation, reward, terminated, truncated, info


def hold_altitude(env):
    """A tiny autopilot: just enough throttle to stop moving up or down."""
    rocket = env.rocket
    mass = DRY_MASS + rocket.fuel
    throttle = (mass * rocket.gravity + mass * 2.0 * (0.0 - rocket.vy)) / MAX_THRUST
    return action(min(1.0, max(0.0, throttle)))


def placed_with_open_legs(env, height, x=0.0):
    """Reset, then open the legs and put the lowest point `height` m up, at `x`."""
    env.reset(options={"settings": StartSettings(x=x, vx=0.0)})
    rocket = env.rocket
    rocket.leg_deploy = 1.0
    rocket.y = rocket.y - (rocket.clearance() - height)


# --- Following Gymnasium's rules --------------------------------------------------------

def test_gymnasiums_own_checker_passes_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")         # Any warning fails the test.
        check_env(RocketLanderEnv(), skip_render_check=True)


def test_observations_stay_inside_their_space_for_a_whole_random_episode():
    env = RocketLanderEnv()
    env.action_space.seed(3)
    observation, info = env.reset(seed=3)
    assert env.observation_space.contains(observation)
    terminated = truncated = False
    while not (terminated or truncated):
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(observation)


def test_an_extreme_start_still_fits_the_observation_space():
    settings = StartSettings(height=100, x=40, vx=-10, vy=-20, angle=30, fuel=5, gravity=1.0)
    env = RocketLanderEnv(settings)
    observation, info = env.reset()
    assert env.observation_space.contains(observation)


def test_absurd_values_are_clipped_to_the_space_instead_of_breaking_it():
    env = RocketLanderEnv(feature_names=["vy", "spin"])
    env.reset()
    env.rocket.vy = -500.0                     # 50 scaled: far past the +-10 limit...
    env.rocket.spin = 80.0
    observation = observe(env.rocket, env.feature_names)
    assert list(observation) == [-OBSERVATION_LIMIT, OBSERVATION_LIMIT]   # ...so clipped.
    assert env.observation_space.contains(observation)


# --- What the pilot sees and does --------------------------------------------------------

def test_the_observation_has_one_scaled_value_per_feature_in_order():
    env = RocketLanderEnv()
    observation, info = env.reset()
    assert observation.shape == (len(DEFAULT_FEATURES),)
    for value, name in zip(observation, DEFAULT_FEATURES):
        feature = FEATURES[name]
        assert value == pytest.approx(feature.read(env.rocket) / feature.scale, rel=1e-6)


def test_a_pilot_can_see_a_chosen_subset_of_features():
    env = RocketLanderEnv(feature_names=["height", "vy"])
    observation, info = env.reset()
    assert env.observation_space.shape == (2,)
    assert observation == pytest.approx([env.rocket.clearance() / 50, env.rocket.vy / 10])


def test_an_unknown_feature_is_refused_right_away():
    with pytest.raises(ValueError, match="wind"):
        RocketLanderEnv(feature_names=["height", "wind"])


def test_actions_map_to_throttle_and_nozzle_and_are_clamped():
    assert to_controls([-1, -1]) == (0.0, -1.0)
    assert to_controls([0, 0]) == (0.5, 0.0)
    assert to_controls([1, 1]) == (1.0, 1.0)
    assert to_controls([5, -9]) == (1.0, -1.0)            # Out of range: clamped.


def test_the_tilt_is_seen_as_sine_and_cosine():
    env = RocketLanderEnv(feature_names=["tilt_sin", "tilt_cos"])
    env.reset()
    env.rocket.angle = np.radians(179)
    near_plus = observe(env.rocket, env.feature_names)
    env.rocket.angle = np.radians(-179)
    near_minus = observe(env.rocket, env.feature_names)
    # Almost the same direction, so almost the same observation.
    assert near_plus == pytest.approx(near_minus, abs=0.04)


# --- Running an episode -------------------------------------------------------------------

def test_one_step_flies_decision_frames_physics_frames():
    env = RocketLanderEnv()
    env.reset()
    env.step(action(0.5))
    assert env.rocket.time == pytest.approx(DECISION_FRAMES * DT)


def test_the_action_is_passed_on_to_the_rocket():
    env = RocketLanderEnv()
    env.reset()
    env.step(action(0.8, gimbal=1.0))
    assert env.rocket.throttle == pytest.approx(0.8)
    assert env.rocket.gimbal > 0                      # The nozzle started swinging right.


def test_episode_options_change_only_that_one_start():
    env = RocketLanderEnv(StartSettings(height=30))
    env.reset(options={"settings": StartSettings(height=70)})
    assert env.rocket.clearance() == pytest.approx(70)
    env.reset()                                       # No options: back to the env's own.
    assert env.rocket.clearance() == pytest.approx(30)


def test_the_same_seed_and_actions_give_the_same_episode():
    def flight(seed):
        env = RocketLanderEnv()
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return [env.step(env.action_space.sample())[0].tobytes() for _ in range(80)]

    assert flight(11) == flight(11)


# --- How episodes end ---------------------------------------------------------------------

def test_falling_with_the_engine_off_crashes_and_terminates():
    env = RocketLanderEnv()
    env.reset()
    observation, reward, terminated, truncated, info = run(env, lambda env: action(0.0))
    assert info["outcome"] == "crashed"
    assert terminated and not truncated


def test_a_calm_landing_on_the_pad_terminates_as_landed():
    env = RocketLanderEnv()
    placed_with_open_legs(env, 0.3)
    observation, reward, terminated, truncated, info = run(env, lambda env: action(0.0))
    assert info["outcome"] == "landed"
    assert terminated and not truncated


def test_a_calm_landing_away_from_the_pad_terminates_as_off_pad():
    env = RocketLanderEnv()
    placed_with_open_legs(env, 0.3, x=-20.0)
    observation, reward, terminated, truncated, info = run(env, lambda env: action(0.0))
    assert info["outcome"] == "off_pad"
    assert terminated and not truncated


def test_climbing_away_is_out_of_bounds():
    env = RocketLanderEnv()
    env.reset()
    observation, reward, terminated, truncated, info = run(env, lambda env: action(1.0))
    assert info["outcome"] == "out_of_bounds"
    assert terminated and not truncated


def test_drifting_too_far_sideways_is_out_of_bounds():
    env = RocketLanderEnv(StartSettings(x=0.0, vx=10.0))
    env.reset()
    observation, reward, terminated, truncated, info = run(env, hold_altitude)
    assert info["outcome"] == "out_of_bounds"
    assert abs(env.rocket.pad_offset()) > MAX_DISTANCE


def test_running_out_of_time_truncates_instead_of_terminating():
    env = RocketLanderEnv(StartSettings(x=0.0, vx=0.0))
    env.reset()
    observation, reward, terminated, truncated, info = run(env, hold_altitude)
    assert info["outcome"] == "timeout"
    assert truncated and not terminated
    assert TIME_LIMIT <= info["time"] < TIME_LIMIT + DECISION_FRAMES * DT + 1e-9
    assert env.rocket.status == "flying"              # Still flying: we just stopped watching.


def test_info_tells_how_it_is_going():
    env = RocketLanderEnv()
    observation, info = env.reset()
    assert info == {"outcome": None, "time": 0.0, "fuel": env.rocket.fuel}


# --- Drawing ---------------------------------------------------------------------------------

def test_without_a_render_mode_nothing_is_drawn_and_pygame_never_loads():
    # A fresh Python, so pygame can't already be loaded by another test.
    code = ("import sys; from ai.rocket_env import RocketLanderEnv; env = RocketLanderEnv(); "
            "env.reset(); env.step(env.action_space.sample()); "
            "print(env.render(), 'pygame' in sys.modules)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True)
    assert result.stdout.split() == ["None", "False"]


def test_rgb_array_returns_a_picture_of_the_window():
    env = RocketLanderEnv(render_mode="rgb_array")
    env.reset(seed=0)
    picture = env.render()
    assert picture.shape == (HEIGHT, WIDTH, 3)        # Rows, columns, red-green-blue.
    assert picture.dtype == np.uint8
    assert picture.std() > 0                          # Not one flat color: something is drawn.
    env.close()


def test_the_picture_changes_as_the_rocket_moves():
    env = RocketLanderEnv(render_mode="rgb_array")
    env.reset(seed=0)
    before = env.render()
    for _ in range(20):
        env.step(action(0.0))
    assert not np.array_equal(before, env.render())
    env.close()


def test_drawing_never_changes_the_flight():
    def flight(render_mode):
        env = RocketLanderEnv(BUILTIN_STAGES["Anywhere"], render_mode=render_mode)
        env.reset(seed=2)
        env.action_space.seed(2)
        observations = []
        for _ in range(60):
            observations.append(env.step(env.action_space.sample())[0].tobytes())
            env.render()
        env.close()
        return observations

    assert flight(None) == flight("rgb_array")


def test_an_unknown_render_mode_is_refused():
    with pytest.raises(ValueError, match="render mode"):
        RocketLanderEnv(render_mode="hologram")


def test_the_registered_name_makes_a_working_environment_that_passes_the_checker():
    env = gymnasium.make("RocketLander-v0", render_mode="rgb_array")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(env.unwrapped)                      # Including the render checks.
    env.close()
