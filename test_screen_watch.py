"""Automated checks for watching a pilot fly: the same episodes evaluate() counts, in real
time, with pause, skip and speed; and the way there from the Pilots screen.

They use built-in pilots (random, autopilot), so no network or PyTorch is needed.
"""

import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

from evaluate import evaluate
from main import make_app
from physics import DT
from pilot_store import PILOT_FORMAT, pilot_folder
from pilots import Autopilot, RandomPilot
from rocket_env import DECISION_FRAMES
from scene import HEIGHT, WIDTH
from screen_pilots import PilotsScreen
from screen_watch import RESULT_FRAMES, Watcher
from stages import BUILTIN_STAGES, Stage


def fly_until(watcher, episodes_done):
    for _ in range(100_000):
        if sum(watcher.tally.values()) >= episodes_done:
            return
        watcher.frame()
    raise AssertionError("the episodes never ended")


# --- Watcher ----------------------------------------------------------------------------------

def test_watching_shows_the_same_episodes_evaluate_counts():
    stage = BUILTIN_STAGES["Anywhere"]
    watcher = Watcher(RandomPilot(seed=0), stage, seed=0)
    starts = [watcher.rocket.settings]
    while sum(watcher.tally.values()) < 5:            # Note each episode's start as it comes.
        episode = watcher.episode
        watcher.frame()
        if watcher.episode != episode:
            starts.append(watcher.rocket.settings)
    report = evaluate(RandomPilot(seed=0), stage, episodes=5, seed=0)
    assert starts[:5] == [result.start for result in report.results]
    assert dict(watcher.tally) == {outcome: report.count(outcome)
                                   for outcome in set(r.outcome for r in report.results)}


def test_the_pilot_is_reset_before_every_episode():
    class Spy(Autopilot):
        resets = 0

        def reset(self):
            self.resets = self.resets + 1

    spy = Spy()
    watcher = Watcher(spy, BUILTIN_STAGES["Gentle"])
    watcher.skip()
    watcher.skip()
    assert spy.resets == watcher.episode == 3


def test_at_normal_speed_the_flight_runs_in_real_time():
    watcher = Watcher(Autopilot(), BUILTIN_STAGES["Gentle"])
    for _ in range(30):
        watcher.frame()
    assert watcher.rocket.time == pytest.approx(30 * DT)        # 30 frames: half a second.


def test_faster_speeds_fly_more_per_frame():
    watcher = Watcher(Autopilot(), BUILTIN_STAGES["Gentle"])
    watcher.faster()                                           # 2x
    for _ in range(30):
        watcher.frame()
    assert watcher.speed == 2 and watcher.rocket.time == pytest.approx(60 * DT)
    for _ in range(3):
        watcher.faster()                                       # 4x, 8x, then back to 1x.
    assert watcher.speed == 1


def test_pausing_stops_everything():
    watcher = Watcher(Autopilot(), BUILTIN_STAGES["Gentle"])
    watcher.frame()
    time = watcher.rocket.time
    watcher.paused = True
    for _ in range(30):
        watcher.frame()
    assert watcher.rocket.time == time


def test_a_result_stays_up_a_moment_then_the_next_episode_starts():
    watcher = Watcher(Autopilot(), BUILTIN_STAGES["Gentle"])
    fly_until(watcher, 1)
    assert watcher.outcome == "landed" and watcher.episode == 1
    for _ in range(RESULT_FRAMES - 1):
        watcher.frame()
    assert watcher.episode == 1                                # Still showing the result...
    watcher.frame()
    assert watcher.episode == 2 and watcher.outcome is None    # ...then the next one.


def test_a_skipped_episode_isnt_counted():
    watcher = Watcher(Autopilot(), BUILTIN_STAGES["Gentle"])
    for _ in range(DECISION_FRAMES * 10):
        watcher.frame()
    watcher.skip()
    assert watcher.episode == 2 and sum(watcher.tally.values()) == 0
    assert watcher.rocket.time == 0


def test_a_crash_explodes_on_screen():
    # Engine off from high up: the body hits hard enough to explode.
    class EngineOff(Autopilot):
        def act(self, observation):
            return [-1.0, 0.0]

    watcher = Watcher(EngineOff(), Stage("High", {"height": 100}))
    fly_until(watcher, 1)
    watcher.frame()
    assert watcher.outcome == "crashed" and watcher.explosion is not None


# --- The screens ------------------------------------------------------------------------------

def write(folder, name, stage):
    manifest = {"name": name, "stage": stage.to_dict(), "steps": 1000, "seed": 0,
                "parallel_rockets": 1, "training_seconds": 1.0,
                "created": "2026-12-01T12:00:00", "format": PILOT_FORMAT}
    pilot_folder(name, folder).mkdir(parents=True)
    (pilot_folder(name, folder) / "pilot.json").write_text(json.dumps(manifest))


@pytest.fixture
def app(tmp_path):
    pygame.init()
    write(tmp_path / "pilots", "marsling", BUILTIN_STAGES["Mars"])
    write(tmp_path / "pilots", "lost", Stage("Gone", {"gravity": 2.0}))   # Deleted since.
    app = make_app()
    app.add("pilots", PilotsScreen(app, tmp_path / "pilots", tmp_path / "stages"))
    app.show("pilots")
    return app


def frame(app, *events):
    app.frame(list(events), pygame.Surface((WIDTH, HEIGHT)))


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode="", mod=0, scancode=0)


def test_watch_starts_on_the_pilots_own_stage(app):
    pilots = app.current
    pilots.list.select(pilots.names.index("marsling"))
    pilots.pick_stages()
    assert pilots.stages[pilots.stage_index][0] == "Mars"


def test_a_pilots_deleted_stage_comes_from_its_manifest(app):
    pilots = app.current
    pilots.list.select(pilots.names.index("lost"))
    pilots.pick_stages()
    name, stage = pilots.stages[pilots.stage_index]
    assert name == "Gone" and stage.values == {"gravity": 2.0}


def test_the_arrows_choose_the_stage_and_enter_watches_on_it(app):
    pilots = app.current
    pilots.list.select(pilots.names.index("marsling"))
    pilots.pick_stages()
    frame(app, key(pygame.K_RIGHT))                   # Mars -> Moon
    frame(app, key(pygame.K_RETURN))
    watch = app.screens["watch"]
    assert app.current is watch
    name, stage, folder = watch.request
    assert name == "marsling" and stage.name == "Moon"


def test_the_pilot_loads_after_loading_has_been_shown(app):
    watch = app.screens["watch"]
    watch.watch("autopilot", BUILTIN_STAGES["Gentle"])
    assert watch.watcher is None
    frame(app)                                        # Draws "Loading..."
    frame(app)                                        # Now it loads, and flies.
    assert watch.watcher is not None and watch.watcher.pilot.name == "autopilot"
    for k in (pygame.K_SPACE, pygame.K_n, pygame.K_f):
        frame(app, key(k))
    assert watch.watcher.paused and watch.watcher.episode == 2 and watch.watcher.speed == 2
    frame(app, key(pygame.K_ESCAPE))
    assert app.current is app.screens["pilots"] and watch.watcher is None


def test_a_pilot_that_cant_load_says_so(app):
    watch = app.screens["watch"]
    watch.watch("nobody", BUILTIN_STAGES["Gentle"])
    frame(app)
    frame(app)
    assert watch.watcher is None and "nobody" in watch.problem
    frame(app)                                        # Shows the problem without trouble.
