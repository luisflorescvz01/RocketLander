"""Automated checks for the Pilots screen: what it shows about each pilot, and deleting.

Pilots here are just manifests written into tmp_path (no networks): the screen only reads
manifests, which is the point of these tests too.
"""

import json
import os
import subprocess
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

from main import make_app
from pilot_store import PILOT_FORMAT, delete_pilot, list_pilots, pilot_folder
from scene import HEIGHT, WIDTH
from screen_lab import LabScreen
from screen_pilots import PilotsScreen, best_test, list_detail, pilot_rows, checkpoint_series
from stages import BUILTIN_STAGES

NEW = {   # Like a pilot saved by today's train.py: continued, with --keep best.
    "name": "worlds2", "stage": BUILTIN_STAGES["Worlds"].to_dict(), "steps": 2_000_000,
    "seed": 1, "parallel_rockets": 12, "processes": True, "ppo": {"batch_size": 256},
    "training_seconds": 330.0, "created": "2026-12-01T19:26:18", "kept": 1_600_000,
    "start_from": "worlds1",
    # The first test has the highest reward, but fewer landings: landings come first.
    "tests": [{"steps": 1_000_000, "landed": 0.88, "crashed": 0.02, "reward": 160.0},
              {"steps": 1_600_000, "landed": 1.0, "crashed": 0.0, "reward": 157.0},
              {"steps": 2_000_000, "landed": 1.0, "crashed": 0.0, "reward": 155.0}],
    "lessons": [{"stage": "Worlds", "steps": 1_000_000}, {"stage": "Worlds", "steps": 2_000_000}],
}
OLD = {   # Like first-gentle: saved before tests, lessons, kept and ppo were recorded.
    "name": "old", "stage": BUILTIN_STAGES["Gentle"].to_dict(), "steps": 1_015_808, "seed": 0,
    "parallel_rockets": 8, "training_seconds": 552.0, "created": "2026-12-01T11:53:00",
}


def write(folder, manifest):
    target = pilot_folder(manifest["name"], folder)
    target.mkdir(parents=True)
    (target / "pilot.json").write_text(json.dumps(dict(manifest, format=PILOT_FORMAT)))


# --- What a manifest says ---------------------------------------------------------------------

def test_a_new_pilot_shows_its_whole_story():
    rows = dict(pilot_rows(NEW))
    assert rows["Trained on"] == "Worlds to 1M → Worlds to 1.6M"   # Up to the kept network.
    assert rows["Kept network"] == "1,600,000 steps (its best test)"
    assert rows["Best test"] == "100% landed at 1.6M"
    assert rows["Started from"] == "worlds1"
    assert rows["Rockets"] == "12 at once, in separate processes"
    assert rows["Batch size"] == "256" and rows["Training time"] == "5.5 min"
    assert rows["Saved"] == "2026-12-01 19:26"


def test_an_old_pilot_shows_what_it_has():
    rows = dict(pilot_rows(OLD))
    assert rows["Trained on"] == "Gentle to 1M"
    assert rows["Kept network"] == "1,015,808 steps (the last one)"
    assert rows["Best test"] == "not tested" and rows["Started from"] == "a new network"
    assert rows["Rockets"] == "8 at once" and rows["Batch size"] == "64"
    assert checkpoint_series(OLD)[0].points == []


def test_the_best_test_has_the_most_landings_then_the_highest_reward():
    assert best_test(NEW)["steps"] == 1_600_000
    assert best_test(OLD) is None


def test_the_list_line_is_short():
    assert list_detail(NEW) == "Worlds · 2M steps · best 100%"
    assert list_detail(OLD) == "Gentle · 1M steps · not tested"


def test_the_chart_has_landed_and_crashed_for_every_test():
    landed, crashed = checkpoint_series(NEW)
    assert landed.points == [(1_000_000, 0.88), (1_600_000, 1.0), (2_000_000, 1.0)]
    assert crashed.points[0] == (1_000_000, 0.02)


# --- The screen -------------------------------------------------------------------------------

@pytest.fixture
def screen(tmp_path):
    pygame.init()
    for manifest in (NEW, OLD):
        write(tmp_path, manifest)
    damaged = pilot_folder("damaged", tmp_path)
    damaged.mkdir()
    (damaged / "pilot.json").write_text(json.dumps({"name": "damaged", "format": 99}))
    app = make_app()
    app.add("pilots", PilotsScreen(app, tmp_path))
    app.show("pilots")
    return app.current


def frame(screen, *events):
    screen.app.frame(list(events), pygame.Surface((WIDTH, HEIGHT)))


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode="", mod=0, scancode=0)


def click(position):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=position, button=1)


def test_every_pilot_is_listed_even_one_that_cant_be_read(screen):
    assert screen.names == ["damaged", "old", "worlds2"]
    assert screen.list.items[0] == ("damaged", "can't be read")
    for _ in screen.names:                            # Each one draws without trouble.
        frame(screen, key(pygame.K_DOWN))


def test_deleting_takes_a_second_press_and_moves_to_the_next(screen, tmp_path):
    screen.list.select(1)                             # "old"
    frame(screen)
    delete = next(b for b in screen.buttons if b.action == "delete").rect.center
    frame(screen, click(delete))
    assert list_pilots(tmp_path) == ["damaged", "old", "worlds2"]
    frame(screen, click(delete))
    assert list_pilots(tmp_path) == ["damaged", "worlds2"]
    assert screen.selected() == "worlds2"


def test_choosing_another_pilot_disarms_delete(screen, tmp_path):
    screen.list.select(1)
    screen.delete()
    frame(screen, key(pygame.K_DOWN), key(pygame.K_UP))
    screen.delete()                                   # A first press again, not the second.
    assert "old" in list_pilots(tmp_path)


def test_with_no_pilots_the_screen_says_how_to_get_one(tmp_path):
    pygame.init()
    app = make_app()
    app.add("pilots", PilotsScreen(app, tmp_path / "none"))
    app.show("pilots")
    frame(app.current)
    assert app.current.selected() is None
    app.current.delete()                              # Nothing to delete: nothing happens.


def test_only_a_real_pilots_folder_can_be_deleted(tmp_path):
    (tmp_path / "notes").mkdir()
    with pytest.raises(FileNotFoundError):
        delete_pilot("notes", tmp_path)
    assert (tmp_path / "notes").exists()


def test_the_game_starts_without_loading_pytorch():
    # Loading PyTorch takes seconds: the game (Home, Fly, Stages, Pilots) must not need it
    # until a pilot really flies. A fresh Python, so no other test has loaded it already.
    code = "import sys, main; print('torch' in sys.modules, 'stable_baselines3' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True)
    # The last line: pygame prints a "Hello from the pygame community" banner first.
    assert result.stdout.splitlines()[-1].split() == ["False", "False"]


# --- EVALUATE ---------------------------------------------------------------------------------
# A pilot folder called "autopilot" loads the built-in autopilot (make_pilot looks for
# built-in names first): a real pilot to test, with no network and no PyTorch.

@pytest.fixture
def testing(tmp_path, monkeypatch):
    import screen_pilots

    monkeypatch.setattr(screen_pilots, "TEST_EPISODES", 5)    # Quick, for the tests.
    pygame.init()
    write(tmp_path, dict(OLD, name="autopilot"))
    write(tmp_path, dict(OLD, name="other"))
    app = make_app()
    app.add("pilots", PilotsScreen(app, tmp_path, tmp_path / "stages"))
    app.add("lab", LabScreen(app, tmp_path, tmp_path / "stages"))    # The same folders.
    app.show("pilots")
    screen = app.current
    screen.list.select(screen.names.index("autopilot"))
    screen.pick_stages()
    return screen


def run_test(screen):
    for _ in range(10_000):
        frame(screen)
        if screen.testing is None:
            return
    raise AssertionError("the test never finished")


def test_evaluate_gives_the_same_result_as_evaluate_py(testing):
    from evaluate import evaluate
    from pilots import Autopilot

    testing.evaluate()
    run_test(testing)
    report = testing.reports[("autopilot", "Gentle")]
    expected = evaluate(Autopilot(), BUILTIN_STAGES["Gentle"], episodes=5, seed=0)
    assert report.results == expected.results


def test_the_pilot_loads_only_after_loading_was_shown(testing):
    testing.evaluate()
    testing.update()                                  # Not drawn yet: nothing loads.
    assert testing.evaluation is None
    frame(testing)                                    # Draws "Loading...", then loads.
    frame(testing)
    assert testing.evaluation is not None


def test_one_test_at_a_time(testing):
    testing.evaluate()
    frame(testing)
    testing.stage_index = [name for name, _ in testing.stages].index("Mars")
    testing.evaluate()                                # Ignored: one is running.
    assert testing.testing == ("autopilot", "Gentle")
    frame(testing)
    assert not next(b for b in testing.buttons if b.action == "evaluate").enabled


def test_each_pilot_and_stage_keeps_its_own_result(testing):
    testing.evaluate()
    run_test(testing)
    testing.stage_index = [name for name, _ in testing.stages].index("Mars")
    testing.evaluate()
    run_test(testing)
    assert set(testing.reports) == {("autopilot", "Gentle"), ("autopilot", "Mars")}
    gravities = {r.start.gravity for r in testing.reports[("autopilot", "Mars")].results}
    assert gravities == {3.71}


def test_deleting_a_pilot_stops_its_test_and_forgets_its_results(testing):
    testing.evaluate()
    run_test(testing)
    testing.evaluate()
    frame(testing)
    testing.delete(), testing.delete()                # Two presses.
    assert testing.testing is None and testing.evaluation is None
    assert testing.reports == {}


def test_train_more_opens_the_lab_set_up_to_continue_the_pilot(testing):
    testing.stage_index = [name for name, _ in testing.stages].index("Mars")
    frame(testing)
    assert next(b for b in testing.buttons if b.action == "train_more").enabled
    testing.train_more()
    lab = testing.app.screens["lab"]
    assert testing.app.current is lab
    assert lab.value("start_from") == "autopilot" and lab.value("stage") == "Mars"
    assert lab.job is None                            # Set up, not started: START is yours.


def test_train_more_waits_while_the_lab_is_busy(testing):
    lab = testing.app.screens["lab"]
    lab.job = object()                                # A training, still running...
    lab.progress = type("Running", (), {"finished": False})()
    testing.train_more()
    assert testing.app.current is testing and "busy" in testing.message
