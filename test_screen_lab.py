"""Automated checks for the Training Lab: setting up, starting, following, stopping, and
closing the game while it trains.

Most checks use a stand-in job that sends scripted messages, so every state can be
reached in an instant. The last one runs a real (tiny) training through the Lab.
"""

import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

import screen_lab
from main import make_app
from pilot_store import PILOT_FORMAT, list_pilots, load_manifest, pilot_folder
from pilots import Autopilot
from scene import HEIGHT, WIDTH
from screen_lab import (
    OUTCOME_COLORS, LabScreen, first_free_name, pilot_name_problem, strip_bars,
)
from screen_pilots import PilotsScreen
from stages import BUILTIN_STAGES

STARTED = {"kind": "started", "steps": 0, "goal": 1_000_000}
PROGRESS = {"kind": "progress", "steps": 24_576, "seconds": 12.0,
            "episodes": [["landed", 150.0], ["crashed", -100.0]]}
TEST = {"kind": "test", "steps": 50_000, "landed": 0.4, "crashed": 0.1, "reward": 20.0}


class FakeJob:
    """Stands in for TrainingJob: sends the scripted messages, one batch per poll."""
    made = []                # Every job made, newest last.

    def __init__(self, **settings):
        self.settings = settings
        self.batches = [[STARTED], [PROGRESS], [TEST]]
        self.started = self.stopped = self.terminated = False
        self.saves_when_stopped = True
        FakeJob.made.append(self)

    def start(self):
        self.started = True

    def poll(self):
        return self.batches.pop(0) if self.batches else []

    def stop(self):
        self.stopped = True
        if self.saves_when_stopped:
            self.batches.append([{"kind": "saved", "name": self.settings["name"],
                                  "steps": 24_577, "kept": 24_577, "stopped_early": True,
                                  "seconds": 12.5}])

    def terminate(self):
        self.terminated = True


def write(folder, name):
    manifest = {"name": name, "stage": BUILTIN_STAGES["Gentle"].to_dict(), "steps": 1000,
                "seed": 0, "parallel_rockets": 1, "training_seconds": 1.0,
                "created": "2026-12-02T12:00:00", "format": PILOT_FORMAT}
    pilot_folder(name, folder).mkdir(parents=True)
    (pilot_folder(name, folder) / "pilot.json").write_text(json.dumps(manifest))


def stand_in_network(path, steps):
    """Loads no network: the autopilot flies instead, named after the steps (no PyTorch)."""
    loaded.append((path, steps))
    pilot = Autopilot()
    pilot.name = f"{steps} steps"
    return pilot


loaded = []                  # Every (path, steps) the stand-in was asked to load.


@pytest.fixture
def lab(tmp_path):
    pygame.init()
    FakeJob.made = []
    loaded.clear()
    write(tmp_path, "RL-01")
    app = make_app()
    app.add("pilots", PilotsScreen(app, tmp_path, tmp_path / "stages"))
    app.add("lab", LabScreen(app, tmp_path, tmp_path / "stages", make_job=FakeJob,
                             load_checkpoint=stand_in_network))
    app.show("lab")
    return app.current


def frame(lab, *events):
    lab.app.frame(list(events), pygame.Surface((WIDTH, HEIGHT)))


def key(k, text=""):
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=text, mod=0, scancode=0)


def press(lab, action):
    frame(lab)
    button = next(b for b in lab.buttons if b.action == action)
    assert button.enabled, f"{action} is faded"
    frame(lab, pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=button.rect.center, button=1))


# --- Setting up ----------------------------------------------------------------------------------

def test_the_lab_opens_ready_with_a_free_name_and_sensible_choices(lab):
    assert lab.name_box.text == "RL-02"               # RL-01 is taken.
    assert [lab.value(name) for name in ("stage", "steps", "start_from", "keep", "seed")] == \
        ["Gentle", 1_000_000, None, "best", 0]


def test_the_choices_list_every_stage_and_every_pilot_to_start_from(lab):
    assert lab.choices["start_from"][0] == [None, "RL-01"]
    stages = lab.choices["stage"][0]
    assert stages[:6] == list(BUILTIN_STAGES)
    lab.change("stage", -1)
    assert lab.value("stage") == "Classic"


def test_start_gives_the_job_the_setup_and_the_lab_settings(lab):
    lab.change("steps", +1)                           # 2M
    lab.change("start_from", +1)                      # RL-01
    press(lab, "start")
    job = FakeJob.made[-1]
    assert job.started
    settings = job.settings
    assert settings["name"] == "RL-02" and settings["steps"] == 2_000_000
    assert settings["stage"] == BUILTIN_STAGES["Gentle"] and settings["start_from"] == "RL-01"
    assert (settings["envs"], settings["processes"], settings["ppo"]) == (12, True,
                                                                         {"batch_size": 256})
    assert settings["keep"] == "best" and settings["folder"] == lab.folder


@pytest.mark.parametrize("name, problem", [("RL-01", "already"), ("my pilot", "Letters"),
                                           ("", "Letters")])
def test_no_training_starts_under_a_name_it_cant_have(lab, name, problem):
    lab.name_box.text = name
    lab.start()
    assert lab.job is None and FakeJob.made == [] and problem in lab.message


def test_the_setup_is_fixed_once_training_starts(lab):
    lab.start()
    lab.change("steps", +1)
    lab.name_box.focused = True                       # Even if the box had focus somehow,
    frame(lab, key(pygame.K_a, "x"))                  # typing goes nowhere.
    assert lab.value("steps") == 1_000_000 and lab.name_box.text == "RL-02"


# --- Following and stopping ----------------------------------------------------------------------

def test_the_lab_follows_the_jobs_messages_and_draws_every_state(lab):
    lab.start()
    frame(lab)                                        # (Polls before the first message.)
    assert lab.progress.status == "training"
    for _ in range(3):
        frame(lab)
    assert lab.progress.steps == 24_576 and lab.progress.episodes == 2
    assert lab.progress.latest_test()["landed"] == 0.4


def test_stop_stops_the_job_and_the_saved_pilot_is_shown(lab):
    lab.start()
    frame(lab), frame(lab)
    press(lab, "stop")
    assert FakeJob.made[-1].stopped and lab.stopping
    frame(lab), frame(lab), frame(lab)
    assert lab.progress.status == "saved" and lab.progress.saved["stopped_early"]
    press(lab, "see_pilots")
    assert lab.app.current is lab.app.screens["pilots"]


def test_new_training_sets_up_the_next_one_keeping_the_choices(lab, tmp_path):
    lab.change("seed", +1)
    lab.start()
    lab.stop()
    for _ in range(5):
        frame(lab)
    write(tmp_path, "RL-02")                          # (The real job would have saved it.)
    press(lab, "new_training")
    assert lab.job is None and lab.name_box.text == "RL-03" and lab.value("seed") == 1
    assert "RL-02" in lab.choices["start_from"][0]    # It can now be continued.


def test_a_failed_training_says_why(lab):
    lab.start()
    FakeJob.made[-1].batches = [[{"kind": "failed", "error": "FileExistsError: taken"}]]
    frame(lab), frame(lab)
    assert lab.progress.status == "failed"
    frame(lab)
    assert not next(b for b in lab.buttons if b.action == "see_pilots").enabled


def test_leaving_the_lab_lets_training_go_on_and_it_catches_up_after(lab):
    lab.start()
    frame(lab, key(pygame.K_ESCAPE))
    assert lab.app.current is lab.app.screens["home"] and not FakeJob.made[-1].stopped
    lab.app.show("lab")
    for _ in range(4):
        frame(lab)
    assert lab.job is FakeJob.made[-1] and lab.progress.steps == 24_576


# --- Closing the game ----------------------------------------------------------------------------

def test_closing_the_game_stops_training_and_waits_for_the_save(lab):
    lab.start()
    frame(lab)
    lab.app.close()
    job = FakeJob.made[-1]
    assert job.stopped and lab.progress.status == "saved" and job.terminated


def test_a_training_that_wont_save_is_ended_anyway(lab, monkeypatch):
    monkeypatch.setattr(screen_lab, "CLOSE_WAIT", 0.2)
    lab.start()
    FakeJob.made[-1].saves_when_stopped = False
    lab.app.close()
    assert FakeJob.made[-1].terminated


def test_closing_without_a_training_does_nothing(lab):
    lab.app.close()
    assert FakeJob.made == []


# --- Names ---------------------------------------------------------------------------------------

def test_names_for_new_pilots(tmp_path):
    assert first_free_name(tmp_path) == "RL-01"
    write(tmp_path, "RL-01"), write(tmp_path, "RL-02")
    assert first_free_name(tmp_path) == "RL-03"
    assert pilot_name_problem("RL-03", tmp_path) is None
    assert "already" in pilot_name_problem("RL-02", tmp_path)


# --- A real training -----------------------------------------------------------------------------

def test_a_real_training_from_start_to_the_pilots_screen(tmp_path, monkeypatch):
    import time

    from training_job import TrainingJob

    monkeypatch.setattr(screen_lab, "ENVS", 1)          # Tiny and quick, for a test.
    monkeypatch.setattr(screen_lab, "PROCESSES", False)
    monkeypatch.setattr(screen_lab, "STEP_CHOICES", [2048, 1_000_000])
    pygame.init()
    app = make_app()
    app.add("pilots", PilotsScreen(app, tmp_path, tmp_path / "stages"))
    lab = LabScreen(app, tmp_path, tmp_path / "stages", make_job=TrainingJob)
    app.add("lab", lab)
    app.show("lab")
    lab.change("steps", -1)                             # 1,000,000 -> 2,048
    lab.start()
    deadline = time.monotonic() + 300
    while not lab.progress.finished and time.monotonic() < deadline:
        frame(lab)
        time.sleep(0.02)
    assert lab.progress.status == "saved", lab.progress.error
    assert list_pilots(tmp_path) == ["RL-01"]
    assert load_manifest("RL-01", tmp_path)["steps"] == 2048
    # The final test's network is loaded (in a thread, with PyTorch) and flies.
    deadline = time.monotonic() + 120
    while lab.view is None and lab.view_problem is None and time.monotonic() < deadline:
        frame(lab)
        time.sleep(0.02)
    assert lab.view_problem is None and lab.view_steps == 2048
    lab.see_pilots()
    assert app.current.selected() == "RL-01"


# --- The outcome strip ---------------------------------------------------------------------------

STRIP_RECT = pygame.Rect(100, 50, 400, 20)


def test_a_strip_fills_from_the_right_newest_last():
    bars = strip_bars(["crashed", "landed"], STRIP_RECT, capacity=4)
    (first, first_color), (last, last_color) = bars
    assert last.right == STRIP_RECT.right and last_color == OUTCOME_COLORS["landed"]
    assert first.right == last.left and first_color == OUTCOME_COLORS["crashed"]
    assert first.width == last.width == 100            # A quarter of the strip each.


def test_a_full_strip_covers_it_exactly_without_gaps():
    # 400 pixels for 7 bars: 57.14... each, so rounding matters (as in the Lab: 532 for 200).
    bars = strip_bars(["landed", "off_pad", "timeout"] * 2 + ["out_of_bounds"], STRIP_RECT,
                      capacity=7)
    assert bars[0][0].left == STRIP_RECT.left and bars[-1][0].right == STRIP_RECT.right
    assert all(a.right == b.left for (a, _), (b, _) in zip(bars, bars[1:]))
    assert all(rect.height == STRIP_RECT.height for rect, _ in bars)


def test_an_empty_strip_has_no_bars():
    assert strip_bars([], STRIP_RECT) == []


def test_the_charts_span_the_whole_training(lab, monkeypatch):
    # The x axis goes from where training started to its goal, so the lines fill up from
    # the left as it goes: here a continued pilot, from 1M to 3M.
    import screen_lab as module

    seen = []
    real_draw_chart = module.draw_chart
    monkeypatch.setattr(module, "draw_chart",
                        lambda *args, **kwargs: seen.append(args[4]) or real_draw_chart(*args, **kwargs))
    lab.start()
    FakeJob.made[-1].batches = [[{"kind": "started", "steps": 1_000_000, "goal": 3_000_000}],
                                [PROGRESS]]
    frame(lab), frame(lab)
    assert all((axes.x_low, axes.x_high) == (1_000_000, 3_000_000) for axes in seen[-2:])


def test_before_training_the_charts_show_the_steps_chosen(lab, monkeypatch):
    import screen_lab as module

    seen = []
    real_draw_chart = module.draw_chart
    monkeypatch.setattr(module, "draw_chart",
                        lambda *args, **kwargs: seen.append(args[4]) or real_draw_chart(*args, **kwargs))
    frame(lab)
    assert (seen[0].x_low, seen[0].x_high) == (0, 1_000_000)


# --- The viewport ----------------------------------------------------------------------------------

def frames_until(lab, condition, limit=2000):
    import time

    for _ in range(limit):
        frame(lab)
        if condition():
            return
        time.sleep(0.001)                             # Room for the loading thread.
    raise AssertionError("it never happened")


def test_the_newest_tested_checkpoint_flies_the_training_stage(lab, tmp_path):
    lab.change("stage", +1)                           # Gentle -> Anywhere
    lab.start()
    frames_until(lab, lambda: lab.view is not None)   # After the test at 50,000 steps.
    assert loaded == [(tmp_path / "RL-02" / "checkpoints" / "000050000.zip", 50_000)]
    assert lab.view_steps == 50_000 and lab.view.stage.name == "Anywhere"
    assert lab.view.speed == 2
    time_before = lab.view.rocket.time
    frame(lab)
    assert lab.view.rocket.time > time_before          # It flies, frame by frame.


def test_a_newer_network_takes_over_between_episodes(lab):
    lab.start()
    frames_until(lab, lambda: lab.view is not None)
    lab.job.batches.append([{"kind": "test", "steps": 100_000, "landed": 0.7,
                             "crashed": 0.0, "reward": 90.0}])
    frames_until(lab, lambda: lab.waiting is not None)
    assert lab.view_steps == 50_000                   # Mid-flight: the old one flies on...
    frames_until(lab, lambda: lab.view_steps == 100_000, limit=20_000)
    assert lab.view.pilot.name == "100000 steps"      # ...until its episode has ended.
    assert sum(lab.view.tally.values()) == 0          # A fresh tally, for the new network.


def test_a_network_that_cant_load_says_so(lab):
    def broken(path, steps):
        raise FileNotFoundError("no such file")

    lab.load_checkpoint = broken
    lab.start()
    frames_until(lab, lambda: lab.view_problem is not None)
    assert "no such file" in lab.view_problem and lab.view is None
    frame(lab)                                        # Drawn, not a crash.


def test_a_new_training_clears_the_viewport(lab, tmp_path):
    lab.start()
    frames_until(lab, lambda: lab.view is not None)
    lab.stop()
    frames_until(lab, lambda: lab.progress.finished)
    write(tmp_path, "RL-02")
    lab.new_training()
    assert lab.view is None and lab.wanted is None


def test_prepare_sets_up_a_continued_training_only_between_trainings(lab):
    assert lab.prepare("RL-01", "Mars")
    assert lab.value("start_from") == "RL-01" and lab.value("stage") == "Mars"
    lab.start()
    assert not lab.prepare("RL-01", "Moon") and lab.value("stage") == "Mars"
