"""Automated checks for TrainingProgress: what the Lab will show, from training's messages.

Most checks feed it hand-made messages, so every number can be worked out by hand. The
last one feeds it a real (tiny) training's messages, as they really come.
"""

import threading

import pytest
import torch

from pilot_store import CHECKPOINT_NAME, checkpoint_path, load_manifest
from stages import BUILTIN_STAGES
from train import train
from training_progress import TrainingProgress, duration_text

torch.set_num_threads(1)


def started(steps=0, goal=1000):
    return {"kind": "started", "steps": steps, "goal": goal}


def progress(steps, seconds, *episodes):
    return {"kind": "progress", "steps": steps, "seconds": seconds, "episodes": list(episodes)}


def checkpoint_test(steps, landed, reward=100.0):
    return {"kind": "test", "steps": steps, "landed": landed, "crashed": 0.0, "reward": reward}


# --- Status and how far along -----------------------------------------------------------------

def test_status_goes_waiting_training_then_saved():
    progress_ = TrainingProgress()
    assert progress_.status == "waiting" and not progress_.finished
    progress_.add(started())
    assert progress_.status == "training"
    progress_.add({"kind": "saved", "name": "x", "steps": 1000, "kept": 1000,
                   "stopped_early": False, "seconds": 9.5})
    assert progress_.status == "saved" and progress_.finished
    assert progress_.saved["kept"] == 1000 and progress_.seconds == 9.5


def test_a_failure_keeps_its_error():
    progress_ = TrainingProgress()
    progress_.add({"kind": "failed", "error": "FileExistsError: taken"})
    assert progress_.status == "failed" and progress_.error == "FileExistsError: taken"
    assert progress_.finished


def test_how_far_along_counts_from_where_it_started():
    progress_ = TrainingProgress()
    assert progress_.fraction() == 0
    progress_.add(started(steps=1000, goal=3000))     # A continued pilot.
    progress_.add(progress(1500, 10.0))
    assert progress_.fraction() == 0.25


def test_time_left_goes_by_the_speed_so_far():
    progress_ = TrainingProgress()
    progress_.add(started(steps=1000, goal=3000))
    assert progress_.time_left() is None              # No speed to go by yet.
    progress_.add(progress(1500, 10.0))               # 500 steps in 10 s...
    assert progress_.time_left() == pytest.approx(30.0)    # ...so 1,500 more take 30 s.


def test_nothing_is_left_once_it_has_ended():
    progress_ = TrainingProgress()
    progress_.add(started(goal=1000))
    progress_.add(progress(500, 5.0))
    progress_.add({"kind": "saved", "name": "x", "steps": 501, "kept": 501,
                   "stopped_early": True, "seconds": 5.1})
    assert progress_.time_left() is None
    assert progress_.fraction() == pytest.approx(0.501)    # Stopped early: short of 1.


# --- The curves and the strip -----------------------------------------------------------------

def test_the_curves_average_the_latest_episodes():
    progress_ = TrainingProgress(recent=4)
    progress_.add(started())
    progress_.add(progress(100, 1.0, ("crashed", -100.0), ("landed", 150.0)))
    progress_.add(progress(200, 2.0, ("landed", 150.0), ("landed", 150.0), ("off_pad", 20.0)))
    # After round 1: 1 of 2 landed. After round 2, the latest 4: landed, landed, landed,
    # off_pad (the crash is too old now).
    assert progress_.landed_curve == [(100, 0.5), (200, 0.75)]
    assert progress_.reward_curve == [(100, 25.0), (200, 117.5)]
    assert progress_.episodes == 5


def test_no_point_before_any_episode_has_ended():
    progress_ = TrainingProgress()
    progress_.add(started())
    progress_.add(progress(100, 1.0))                 # A round with no episode ending.
    assert progress_.landed_curve == [] and progress_.reward_curve == []


def test_the_strip_keeps_the_latest_outcomes_in_order():
    progress_ = TrainingProgress(strip=3)
    progress_.add(started())
    progress_.add(progress(100, 1.0, ("crashed", 0.0), ("off_pad", 0.0)))
    progress_.add(progress(200, 2.0, ("landed", 0.0), ("landed", 0.0)))
    assert list(progress_.strip) == ["off_pad", "landed", "landed"]


# --- Checkpoint tests -------------------------------------------------------------------------

def test_tests_are_kept_with_the_best_and_the_latest():
    progress_ = TrainingProgress()
    assert progress_.best_test() is None and progress_.latest_test() is None
    for message in (checkpoint_test(100, 0.5, 90.0), checkpoint_test(200, 0.9, 80.0),
                    checkpoint_test(300, 0.9, 85.0),
                    checkpoint_test(400, 0.7, 120.0)):
        progress_.add(message)
    assert progress_.best_test()["steps"] == 300      # Most landings, then the highest reward.
    assert progress_.latest_test()["steps"] == 400
    assert "kind" not in progress_.tests[0]


def test_a_checkpoint_is_found_by_its_steps(tmp_path):
    path = checkpoint_path("RL-07", 65_536, tmp_path)
    assert path == tmp_path / "RL-07" / "checkpoints" / "000065536.zip"
    assert CHECKPOINT_NAME.format(65_536) == "000065536.zip"


# --- Durations --------------------------------------------------------------------------------

@pytest.mark.parametrize("seconds, text", [(0, "0 s"), (44.6, "45 s"), (185, "3 min 05 s"),
                                           (3720, "1 h 02 min")])
def test_durations_read_like_people_say_them(seconds, text):
    assert duration_text(seconds) == text


# --- A real training's messages ---------------------------------------------------------------

def test_a_real_trainings_messages_add_up(tmp_path):
    progress_ = TrainingProgress()
    train("real", BUILTIN_STAGES["Gentle"], steps=3 * 2048, envs=1, folder=tmp_path,
          quiet=True, checkpoint_every=2048, test_episodes=2, report=progress_.add,
          stop=threading.Event())
    manifest = load_manifest("real", tmp_path)
    assert progress_.status == "saved" and progress_.fraction() == 1
    assert progress_.steps == manifest["steps"] and progress_.tests == manifest["tests"]
    assert [steps for steps, _ in progress_.landed_curve] == [2048, 4096, 6144]
    assert all(0 <= rate <= 1 for _, rate in progress_.landed_curve)
    assert len(progress_.strip) == progress_.episodes > 0
    # The latest checkpoint is on disk, where the Lab's viewport will look for it.
    assert checkpoint_path("real", progress_.latest_test()["steps"], tmp_path).exists()
