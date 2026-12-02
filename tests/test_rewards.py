"""Automated checks for the rewards in rewards.py: do the numbers want what we want?"""

import math

import numpy as np
import pytest

from ai.evaluate import evaluate
from sim.physics import DRY_MASS, MAX_THRUST, PAD_WIDTH, SAFE_SPEED, Rocket, StartSettings
from ai.pilots import Autopilot, EngineOffPilot, Pilot, RandomPilot
from ai.rewards import Rewards, outcome_terms, potential, step_terms
from ai.rocket_env import FEATURES, RocketLanderEnv
from sim.stages import BUILTIN_STAGES, FixedStart


# --- Pilots that end episodes in particular ways ---------------------------------------------

class AimAside(Autopilot):
    """The autopilot, fooled into thinking the pad is 15 m to the right: lands off the pad."""
    name = "aim aside"

    def act(self, observation):
        fooled = np.array(observation)
        fooled[self.feature_names.index("pad_offset")] -= 15 / FEATURES["pad_offset"].scale
        return super().act(fooled)


class RoughAutopilot(Autopilot):
    """The autopilot, touching down at 3.5 m/s instead of 1: safe, but hard."""
    name = "rough"
    MIN_DESCENT = 3.5


class Hover(Pilot):
    """Just enough throttle to stop moving up or down, forever: ends in a timeout."""
    name = "hover"

    def act(self, observation):
        seen = {name: value * FEATURES[name].scale
                for name, value in zip(self.feature_names, observation)}
        mass = DRY_MASS + seen["fuel"]
        throttle = mass * (seen["gravity"] - 2 * seen["vy"]) / MAX_THRUST
        return np.array([2 * min(1.0, max(0.0, throttle)) - 1, 0.0], dtype=np.float32)


class FlyAway(Pilot):
    """Full throttle straight up: out of bounds."""
    name = "fly away"

    def act(self, observation):
        return np.array([1.0, 0.0], dtype=np.float32)


def episode_reward(pilot, start):
    """Fly one episode from exactly this start. Returns (outcome, total reward)."""
    result = evaluate(pilot, FixedStart(start), episodes=1).results[0]
    return result.outcome, result.reward


# --- The ranking: the most important test of all ---------------------------------------------

@pytest.mark.parametrize("start", [StartSettings(),
                                   StartSettings(height=60, x=10, vx=-2, vy=-5),
                                   StartSettings(height=25, x=-25, vx=0, vy=-3, gravity=3.71)])
def test_from_the_same_start_the_rewards_rank_every_ending_correctly(start):
    pilots = [Autopilot(), RoughAutopilot(), AimAside(), Hover(), EngineOffPilot(), FlyAway()]
    endings = [episode_reward(pilot, start) for pilot in pilots]
    assert [outcome for outcome, reward in endings] == [
        "landed", "landed", "off_pad", "timeout", "crashed", "out_of_bounds"]
    rewards = [reward for outcome, reward in endings]
    assert rewards == sorted(rewards, reverse=True)        # Best ending, highest reward.


def test_every_pilot_scores_in_the_right_order_on_every_stage():
    for stage in BUILTIN_STAGES.values():
        def average(pilot):
            report = evaluate(pilot, stage, episodes=10, seed=5)
            return report.mean(result.reward for result in report.results)

        assert average(Autopilot()) > 100 > 0 > average(RandomPilot(seed=5))


# --- How episodes end ---------------------------------------------------------------------------

def landed_rocket(offset, touchdown_speed):
    rocket = Rocket(StartSettings(x=offset, vx=0.0))
    rocket.impact_speed = touchdown_speed
    return rocket


def test_a_perfect_landing_earns_every_bonus():
    terms = outcome_terms(Rewards(), landed_rocket(0.0, 0.0), "landed")
    assert terms == {"landed": 100.0, "landed_center": 20.0, "landed_gently": 20.0}


def test_landing_bonuses_shrink_toward_the_pad_edge_and_the_safe_speed():
    edge = outcome_terms(Rewards(), landed_rocket(PAD_WIDTH / 2, SAFE_SPEED), "landed")
    assert edge["landed_center"] == pytest.approx(0.0) and edge["landed_gently"] == pytest.approx(0.0)
    halfway = outcome_terms(Rewards(), landed_rocket(PAD_WIDTH / 4, SAFE_SPEED / 2), "landed")
    assert halfway["landed_center"] == pytest.approx(10.0)
    assert halfway["landed_gently"] == pytest.approx(10.0)


@pytest.mark.parametrize("outcome, value", [("off_pad", 20.0), ("crashed", -100.0),
                                            ("out_of_bounds", -100.0)])
def test_other_endings_earn_their_fixed_value(outcome, value):
    assert outcome_terms(Rewards(), Rocket(), outcome) == {outcome: value}


@pytest.mark.parametrize("outcome", [None, "timeout"])
def test_flying_and_running_out_of_time_earn_nothing_for_the_ending(outcome):
    assert outcome_terms(Rewards(), Rocket(), outcome) == {}


def test_custom_weights_are_used():
    env = RocketLanderEnv(rewards=Rewards(crashed=-500.0))
    env.reset()
    while True:
        observation, reward, terminated, truncated, info = env.step(EngineOffPilot().act(None))
        if terminated or truncated:
            break
    assert info["reward_terms"]["crashed"] == -500.0


# --- Shaping ----------------------------------------------------------------------------------

def test_the_potential_is_zero_for_a_perfect_landing_and_worse_further_from_it():
    rewards = Rewards()
    rocket = Rocket(StartSettings(x=0.0, vx=0.0))
    rocket.leg_deploy = 1.0
    rocket.y = rocket.y - rocket.clearance()          # Feet on the pad's center, still, upright.
    assert potential(rewards, rocket) == pytest.approx(0.0, abs=1e-9)
    worse = []
    for change in ("higher", "faster", "tilted"):
        moved = Rocket(StartSettings(x=0.0, vx=0.0))
        moved.leg_deploy = 1.0
        moved.y = moved.y - moved.clearance()
        if change == "higher":
            moved.y = moved.y + 10
        elif change == "faster":
            moved.vy = -5.0
        else:
            moved.angle = math.radians(20)
        worse.append(potential(rewards, moved))
    assert all(value < -5 for value in worse)


@pytest.mark.parametrize("pilot", [Autopilot(), RandomPilot(seed=2), EngineOffPilot(), Hover()],
                         ids=lambda pilot: pilot.name)
def test_shaping_over_an_episode_is_the_potential_at_the_end_minus_the_start(pilot):
    # Whatever happens in between: so shaping can't be farmed by going back and forth.
    env = RocketLanderEnv(BUILTIN_STAGES["Anywhere"])
    observation, info = env.reset(seed=6)
    start = potential(env.rewards, env.rocket)
    shaping = 0.0
    while True:
        observation, reward, terminated, truncated, info = env.step(pilot.act(observation))
        shaping = shaping + info["reward_terms"]["shaping"]
        if terminated or truncated:
            break
    assert shaping == pytest.approx(potential(env.rewards, env.rocket) - start)


def test_going_away_and_coming_back_earns_no_shaping():
    rewards = Rewards()
    there_and_back = [-40.0, -55.0, -70.0, -55.0, -40.0]     # Potentials along the way.
    total = sum(step_terms(rewards, before, after, 0.0)["shaping"]
                for before, after in zip(there_and_back, there_and_back[1:]))
    assert total == pytest.approx(0.0)


# --- Fuel and the sum ----------------------------------------------------------------------------

def test_fuel_costs_point_three_per_kg_and_nothing_with_the_engine_off():
    assert step_terms(Rewards(), 0.0, 0.0, 2.0)["fuel"] == pytest.approx(-0.6)
    env = RocketLanderEnv()
    env.reset()
    observation, reward, terminated, truncated, info = env.step(EngineOffPilot().act(None))
    assert info["reward_terms"]["fuel"] == 0.0


def test_each_reward_is_the_sum_of_its_terms():
    env = RocketLanderEnv(BUILTIN_STAGES["Gentle"])
    pilot = Autopilot()
    observation, info = env.reset(seed=1)
    while True:
        observation, reward, terminated, truncated, info = env.step(pilot.act(observation))
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        if terminated or truncated:
            break
    assert "landed" in info["reward_terms"]
