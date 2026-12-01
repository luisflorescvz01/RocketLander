"""Automated checks for saving, loading and flying trained pilots.

Every test works in pytest's tmp_path: a fresh, empty folder for each test, deleted
afterwards. Your real pilots/ folder is never touched.
"""

import json

import numpy as np
import pytest
import torch

from evaluate import evaluate, make_pilot
from pilot_store import PILOT_FORMAT, list_pilots, load_manifest, pilot_folder, save_pilot
from pilots import TrainedPilot
from rocket_env import DEFAULT_FEATURES, RocketLanderEnv
from stages import BUILTIN_STAGES
from train import train

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One tiny pilot, trained once and shared by the tests below (training takes seconds)."""
    folder = tmp_path_factory.mktemp("pilots")
    train("tiny", BUILTIN_STAGES["Gentle"], steps=2048, envs=1, folder=folder, quiet=True)
    return folder


# --- Names ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["RL-01", "moon_lander", "a", "X" * 32])
def test_good_names_are_accepted(name, tmp_path):
    assert pilot_folder(name, tmp_path).name == name


@pytest.mark.parametrize("name", ["", "two words", "../escape", "dot.name", "-dash-first", "X" * 33])
def test_names_that_would_make_odd_folders_are_refused(name, tmp_path):
    with pytest.raises(ValueError):
        pilot_folder(name, tmp_path)


# --- Training saves a complete pilot -------------------------------------------------------------

def test_training_saves_a_model_and_a_manifest(trained):
    folder = pilot_folder("tiny", trained)
    assert (folder / "model.zip").exists()
    manifest = load_manifest("tiny", trained)
    assert manifest["name"] == "tiny"
    assert manifest["format"] == PILOT_FORMAT
    assert manifest["feature_names"] == list(DEFAULT_FEATURES)
    assert manifest["stage"]["name"] == "Gentle"
    assert manifest["steps"] >= 2048                  # What was really trained.
    assert manifest["rewards"]["landed"] == 100.0


def test_a_saved_pilot_is_listed(trained):
    assert list_pilots(trained) == ["tiny"]


def test_training_refuses_to_replace_a_pilot_by_accident(trained):
    with pytest.raises(FileExistsError):
        train("tiny", BUILTIN_STAGES["Gentle"], steps=2048, envs=1, folder=trained, quiet=True)


def test_a_name_clash_is_found_before_any_training_starts(trained, monkeypatch):
    # Make "training" fail loudly: if train() got that far, the name check came too late,
    # after (in real life) maybe an hour of training thrown away.
    import train as train_module

    def no_training(*args, **kwargs):
        raise AssertionError("training started despite the name clash")

    monkeypatch.setattr(train_module.PPO, "learn", no_training)   # Undone after the test.
    with pytest.raises(FileExistsError):
        train("tiny", BUILTIN_STAGES["Gentle"], steps=10**9, envs=1, folder=trained, quiet=True)


def test_saving_refuses_to_replace_a_pilot_by_accident(trained, tmp_path):
    pilot = TrainedPilot("tiny", trained)
    save_pilot(pilot.model, {"name": "copy"}, tmp_path)
    with pytest.raises(FileExistsError):
        save_pilot(pilot.model, {"name": "copy"}, tmp_path)
    save_pilot(pilot.model, {"name": "copy"}, tmp_path, overwrite=True)    # Asked for: fine.


# --- Loading ---------------------------------------------------------------------------------------

def test_a_loaded_pilot_decides_exactly_like_the_trained_network(trained):
    pilot = TrainedPilot("tiny", trained)
    env = RocketLanderEnv(BUILTIN_STAGES["Gentle"])
    observation, info = env.reset(seed=0)
    for _ in range(30):
        expected, _ = pilot.model.predict(observation, deterministic=True)
        action = pilot.act(observation)
        assert np.array_equal(action, expected)
        assert env.action_space.contains(action)
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break


def test_a_loaded_pilot_flies_through_the_evaluation(trained):
    report = evaluate(TrainedPilot("tiny", trained), BUILTIN_STAGES["Gentle"], episodes=3)
    assert len(report.results) == 3


def test_a_pilot_sees_the_features_from_its_manifest(trained, tmp_path):
    # Pretend "tiny" was trained when the features came in a different order: the pilot
    # must ask for exactly its own list, whatever the environment's default is now.
    path = pilot_folder("tiny", trained) / "pilot.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["feature_names"] = list(reversed(manifest["feature_names"]))
    renamed = dict(manifest, name="reordered")
    save_pilot(TrainedPilot("tiny", trained).model, renamed, tmp_path)
    assert TrainedPilot("reordered", tmp_path).feature_names == tuple(reversed(DEFAULT_FEATURES))


def test_a_missing_pilot_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="nobody"):
        TrainedPilot("nobody", tmp_path)


def test_a_pilot_saved_in_an_unknown_format_is_refused(trained, tmp_path):
    save_pilot(TrainedPilot("tiny", trained).model, {"name": "future"}, tmp_path)
    path = pilot_folder("future", tmp_path) / "pilot.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["format"] = PILOT_FORMAT + 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        load_manifest("future", tmp_path)


def test_built_in_pilots_are_found_by_name_before_saved_ones():
    assert make_pilot("autopilot").name == "autopilot"
    assert make_pilot("random").name == "random"
