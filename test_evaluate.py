"""Automated checks for the pilots in pilots.py and the evaluation in evaluate.py."""

import numpy as np
import pytest

from evaluate import OUTCOMES, Evaluation, Report, compare, evaluate, run_episode
from physics import PAD_WIDTH, SAFE_SPEED, StartSettings
from pilots import Autopilot, EngineOffPilot, Pilot, RandomPilot
from rocket_env import RocketLanderEnv
from stages import BUILTIN_STAGES, FixedStart


class HoldPilot(Pilot):
    """Always gives the same action. Remembers how often it was reset."""
    name = "hold"

    def __init__(self, action, feature_names=None):
        self.action = np.array(action, dtype=np.float32)
        if feature_names is not None:
            self.feature_names = feature_names
        self.resets = 0
        self.seen = []                       # The observations it was shown.

    def reset(self):
        self.resets += 1

    def act(self, observation):
        self.seen.append(observation)
        return self.action


# --- Pilots ------------------------------------------------------------------------------------

def test_the_base_pilot_has_no_way_of_flying():
    with pytest.raises(NotImplementedError):
        Pilot().act(np.zeros(13))


def test_the_random_pilot_stays_inside_the_action_space():
    env = RocketLanderEnv()
    pilot = RandomPilot(seed=1)
    actions = [pilot.act(None) for _ in range(500)]
    assert all(env.action_space.contains(action) for action in actions)
    assert len({tuple(action) for action in actions}) == 500        # Really random.


def test_the_random_pilot_repeats_itself_with_the_same_seed():
    first, second = RandomPilot(seed=4), RandomPilot(seed=4)
    assert all(np.array_equal(first.act(None), second.act(None)) for _ in range(50))


# --- One episode ---------------------------------------------------------------------------------

def test_an_episode_reports_how_it_went():
    env = RocketLanderEnv()
    result = run_episode(env, EngineOffPilot(), seed=0)
    assert result.outcome == "crashed"
    assert result.start == StartSettings()           # Classic stage: the default start.
    assert result.fuel_used == 0.0                    # The engine never fired.
    # Falling from 40 m, the legs are only half open at the ground: the body hits first,
    # so no foot ever touched down.
    assert result.touchdown_speed is None
    assert result.time == pytest.approx(env.rocket.time)


def test_fuel_used_counts_from_the_episodes_own_start():
    env = RocketLanderEnv(FixedStart(StartSettings(fuel=12.0, x=0, vx=0)))
    result = run_episode(env, HoldPilot([1.0, 0.0]), seed=0)   # Full throttle until out of bounds.
    assert result.outcome == "out_of_bounds"
    assert 0 < result.fuel_used <= 12.0


def test_the_pilot_is_reset_before_every_episode():
    pilot = HoldPilot([-1.0, 0.0])
    evaluate(pilot, BUILTIN_STAGES["Classic"], episodes=4)
    assert pilot.resets == 4


def test_the_pilot_sees_exactly_the_features_it_asks_for():
    pilot = HoldPilot([-1.0, 0.0], feature_names=("height", "vy"))
    evaluate(pilot, BUILTIN_STAGES["Classic"], episodes=1)
    assert all(observation.shape == (2,) for observation in pilot.seen)


# --- A whole evaluation --------------------------------------------------------------------------

def test_every_episode_is_counted_once():
    report = evaluate(RandomPilot(seed=0), BUILTIN_STAGES["Gentle"], episodes=30)
    assert len(report.results) == 30
    assert sum(report.count(outcome) for outcome in OUTCOMES) == 30
    assert sum(report.rate(outcome) for outcome in OUTCOMES) == pytest.approx(1.0)


def test_the_same_seed_gives_the_same_report():
    def outcomes(seed):
        report = evaluate(RandomPilot(seed=0), BUILTIN_STAGES["Anywhere"], episodes=15, seed=seed)
        return [(r.start, r.outcome, r.time) for r in report.results]

    assert outcomes(3) == outcomes(3)
    assert outcomes(3) != outcomes(4)


def test_every_pilot_meets_the_same_starts():
    stage = BUILTIN_STAGES["Anywhere"]
    random_starts = [r.start for r in evaluate(RandomPilot(seed=9), stage, 12).results]
    engine_off_starts = [r.start for r in evaluate(EngineOffPilot(), stage, 12).results]
    assert random_starts == engine_off_starts           # A fair comparison.
    assert len({start.x for start in random_starts}) == 12   # And they really vary.


def test_landing_averages_only_count_landings():
    report = Report("test", "test", 0, [])
    assert report.mean([]) is None                       # Nothing to average.
    assert report.mean([2.0, 4.0]) == 3.0
    env = RocketLanderEnv(FixedStart(StartSettings(x=0, vx=0)))
    report.results.append(run_episode(env, EngineOffPilot(), seed=0))
    assert report.landings() == []                      # A crash isn't a landing.


# --- The autopilot ---------------------------------------------------------------------------------

@pytest.mark.parametrize("stage_name", sorted(BUILTIN_STAGES))
def test_the_autopilot_lands_from_every_builtin_stage(stage_name):
    # The autopilot proves every stage can be solved, by a pilot that only sees what a
    # trained pilot sees.
    report = evaluate(Autopilot(), BUILTIN_STAGES[stage_name], episodes=30, seed=7)
    assert report.rate("landed") >= 0.95
    assert report.count("crashed") == 0


def test_the_autopilot_touches_down_gently_near_the_pad_center():
    report = evaluate(Autopilot(), BUILTIN_STAGES["Anywhere"], episodes=30, seed=1)
    landings = report.landings()
    assert max(result.touchdown_speed for result in landings) < 0.5 * SAFE_SPEED
    assert max(abs(result.pad_offset) for result in landings) < 0.5 * PAD_WIDTH / 2


def test_the_autopilot_only_needs_what_the_pilot_sees():
    # It reads nothing from the rocket itself: the same observation gives the same action.
    env = RocketLanderEnv(BUILTIN_STAGES["Anywhere"])
    observation, info = env.reset(seed=3)
    first = Autopilot().act(observation)
    env.rocket.x = env.rocket.x + 50                 # Change the rocket, not the observation...
    assert np.array_equal(Autopilot().act(observation), first)   # ...same decision.


def test_the_autopilot_beats_the_random_pilot():
    stage = BUILTIN_STAGES["Gentle"]
    assert evaluate(Autopilot(), stage, 20).rate("landed") > evaluate(RandomPilot(), stage, 20).rate("landed")


# --- Comparing pilots -----------------------------------------------------------------------------

def test_a_comparison_flies_every_pilot_on_every_stage_from_the_same_starts():
    reports = compare(["random", "engine-off"], ["Gentle", "Mars"], episodes=5, seed=2)
    assert set(reports) == {("random", "Gentle"), ("random", "Mars"),
                            ("engine-off", "Gentle"), ("engine-off", "Mars")}
    for stage in ("Gentle", "Mars"):
        starts = [[r.start for r in reports[(pilot, stage)].results]
                  for pilot in ("random", "engine-off")]
        assert starts[0] == starts[1]                   # Same starts for both pilots.


# --- A little at a time ---------------------------------------------------------------------

def test_an_evaluation_in_tiny_slices_flies_the_same_episodes():
    stage = BUILTIN_STAGES["Anywhere"]
    sliced = Evaluation(RandomPilot(seed=0), stage, episodes=6, seed=3)
    slices = 0
    while not sliced.advance(seconds=0):        # As little as possible each time.
        slices = slices + 1
    whole = evaluate(RandomPilot(seed=0), stage, episodes=6, seed=3)
    assert slices > 100                         # It really did stop and go on, many times...
    assert sliced.report().results == whole.results     # ...and nothing changed.


def test_an_evaluation_knows_how_far_along_it_is():
    evaluation = Evaluation(EngineOffPilot(), BUILTIN_STAGES["Gentle"], episodes=4)
    assert evaluation.progress == 0 and not evaluation.done
    while len(evaluation.results) < 1:
        evaluation.advance(seconds=0)
    assert evaluation.progress == 0.25
    assert evaluation.advance() and evaluation.progress == 1     # None: to the end.
