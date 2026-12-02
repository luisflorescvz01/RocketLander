"""Automated checks for saving, loading and flying trained pilots.

Every test works in pytest's tmp_path: a fresh, empty folder for each test, deleted
afterwards. Your real pilots/ folder is never touched.
"""

import json

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from evaluate import evaluate, make_pilot
from pilot_store import PILOT_FORMAT, list_pilots, load_manifest, pilot_folder, save_pilot
from pilots import TrainedPilot
from rocket_env import DEFAULT_FEATURES, RocketLanderEnv
from stages import BUILTIN_STAGES
from train import EVALUATION_SEED, parse_arguments, ppo_settings, train

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One tiny pilot, trained once and shared by the tests below (training takes seconds)."""
    folder = tmp_path_factory.mktemp("pilots")
    train("tiny", BUILTIN_STAGES["Gentle"], steps=2048, envs=1, folder=folder, quiet=True,
          test_episodes=2)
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


# --- Checkpoints during training -----------------------------------------------------------------

def tiny_run(folder, name="ticks", keep="last"):
    """Three rounds of 2,048 steps, a checkpoint after each, tested on 2 fixed starts."""
    train(name, BUILTIN_STAGES["Gentle"], steps=3 * 2048, envs=1, folder=folder, quiet=True,
          checkpoint_every=2048, test_episodes=2, keep=keep)
    return load_manifest(name, folder)


def parameters(model):
    return [p.detach().numpy().copy() for p in model.policy.parameters()]


@pytest.fixture(scope="module")
def ticks(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ticks")
    return folder, tiny_run(folder)


def test_every_checkpoint_is_saved_and_tested(ticks):
    folder, manifest = ticks
    steps = [test["steps"] for test in manifest["tests"]]
    assert steps == [2048, 4096, 6144]
    files = sorted(path.name for path in (pilot_folder("ticks", folder) / "checkpoints").iterdir())
    assert files == ["000002048.zip", "000004096.zip", "000006144.zip"]   # In order of steps.
    for test in manifest["tests"]:
        assert 0 <= test["landed"] <= 1 and 0 <= test["crashed"] <= 1


def test_keep_last_keeps_the_final_network(ticks):
    folder, manifest = ticks
    assert manifest["kept"] == manifest["steps"] == 6144
    final = PPO.load(pilot_folder("ticks", folder) / "checkpoints" / "000006144.zip")
    kept = TrainedPilot("ticks", folder).model
    assert all(np.array_equal(a, b) for a, b in zip(parameters(final), parameters(kept)))


def test_keep_best_keeps_the_best_tested_checkpoint(tmp_path, monkeypatch):
    # Make the first checkpoint test best, so "best" and "last" really differ.
    import train as train_module

    real_check = train_module.Checkpoints.check

    def check(self):
        real_check(self)
        self.results[-1]["landed"] = 1.0 if len(self.results) == 1 else 0.0

    monkeypatch.setattr(train_module.Checkpoints, "check", check)
    manifest = tiny_run(tmp_path, "keeper", keep="best")
    assert manifest["kept"] == 2048                      # The first checkpoint, not the last.
    # The kept network's lesson ended at that checkpoint, not where training stopped.
    assert manifest["lessons"] == [{"stage": "Gentle", "steps": 2048}]
    first = PPO.load(pilot_folder("keeper", tmp_path) / "checkpoints" / "000002048.zip")
    kept = TrainedPilot("keeper", tmp_path).model
    assert all(np.array_equal(a, b) for a, b in zip(parameters(first), parameters(kept)))


def test_the_best_test_has_the_most_landings_then_the_highest_reward():
    from train import Checkpoints

    checkpoints = Checkpoints(1, None, None, 1)
    checkpoints.results = [{"steps": 1, "landed": 0.5, "reward": 90.0},
                           {"steps": 2, "landed": 0.8, "reward": 50.0},
                           {"steps": 3, "landed": 0.8, "reward": 70.0},
                           {"steps": 4, "landed": 0.6, "reward": 99.0}]
    assert checkpoints.best()["steps"] == 3


def test_checkpoint_tests_use_the_same_starts_every_time(ticks, tmp_path):
    # The same network, tested twice by the checkpoint code itself, scores exactly the same.
    from stable_baselines3.common.logger import configure

    from train import Checkpoints

    folder, manifest = ticks
    model = TrainedPilot("ticks", folder).model
    model.set_logger(configure(None, []))           # A logger that writes nowhere.
    checkpoints = Checkpoints(1, tmp_path, BUILTIN_STAGES["Gentle"], 3, show=False)
    checkpoints.init_callback(model)                # What training does for every callback.
    checkpoints.check()
    checkpoints.check()
    first, second = checkpoints.results
    assert first == second


def test_an_unknown_keep_is_refused_before_training(tmp_path, monkeypatch):
    # As with name clashes: "training" fails loudly, so a missing check can't hide (or hang).
    import train as train_module

    def no_training(*args, **kwargs):
        raise AssertionError("training started with an unknown keep")

    monkeypatch.setattr(train_module.PPO, "learn", no_training)
    with pytest.raises(ValueError, match="keep"):
        train("odd", BUILTIN_STAGES["Gentle"], steps=2048, folder=tmp_path, keep="newest")


def test_overwriting_starts_with_a_clean_folder(tmp_path):
    tiny_run(tmp_path, "again")
    leftover = pilot_folder("again", tmp_path) / "checkpoints" / "999999999.zip"
    leftover.write_text("an old checkpoint")
    train("again", BUILTIN_STAGES["Gentle"], steps=2048, envs=1, folder=tmp_path, quiet=True,
          checkpoint_every=2048, test_episodes=2, overwrite=True)
    assert not leftover.exists()


# --- Training settings ---------------------------------------------------------------------------

def test_rockets_can_fly_in_separate_processes(tmp_path):
    train("multi", BUILTIN_STAGES["Gentle"], steps=2048, envs=2, folder=tmp_path, quiet=True,
          test_episodes=1, processes=True)
    manifest = load_manifest("multi", tmp_path)
    assert manifest["processes"] is True and manifest["parallel_rockets"] == 2


def test_changed_ppo_settings_are_used_and_recorded(tmp_path):
    train("batches", BUILTIN_STAGES["Gentle"], steps=2048, envs=1, folder=tmp_path, quiet=True,
          test_episodes=1, ppo={"batch_size": 256})
    assert load_manifest("batches", tmp_path)["ppo"] == {"batch_size": 256}
    assert TrainedPilot("batches", tmp_path).model.batch_size == 256


def test_command_line_defaults_are_the_tested_fast_settings():
    # The settings the step 23 experiments chose: 12 rockets in processes, batch 256.
    args = parse_arguments(["--name", "fast"])
    assert (args.envs, args.processes, args.batch_size) == (12, True, 256)
    assert ppo_settings(args) == {"batch_size": 256}


def test_the_old_settings_can_still_be_chosen():
    args = parse_arguments(["--name", "slow", "--envs", "8", "--no-processes",
                            "--batch-size", "64"])
    assert (args.envs, args.processes) == (8, False)
    assert ppo_settings(args) == {}          # 64 is PPO's own default: nothing to record.


# --- Continuing a saved pilot (a curriculum) ---------------------------------------------------

@pytest.fixture(scope="module")
def lessons(tmp_path_factory):
    """A tiny pilot trained on Gentle, then a second one continuing from it on Anywhere."""
    folder = tmp_path_factory.mktemp("lessons")
    train("first", BUILTIN_STAGES["Gentle"], steps=3 * 2048, envs=1, folder=folder, quiet=True,
          test_episodes=2, ppo={"batch_size": 128})
    before = (pilot_folder("first", folder) / "model.zip").read_bytes()
    train("second", BUILTIN_STAGES["Anywhere"], steps=2 * 2048, envs=1, folder=folder,
          quiet=True, test_episodes=2, checkpoint_every=2 * 2048, start_from="first")
    return folder, before


def test_a_continued_pilot_starts_with_the_saved_network(lessons):
    # Its first test, before any new learning, must match the saved pilot flying the new
    # stage. A fresh network would fly differently and score a different reward.
    folder, _ = lessons
    first = load_manifest("first", folder)
    starting_test = load_manifest("second", folder)["tests"][0]
    assert starting_test["steps"] == first["steps"]
    report = evaluate(TrainedPilot("first", folder), BUILTIN_STAGES["Anywhere"], 2,
                      EVALUATION_SEED)
    assert starting_test["reward"] == round(report.mean(r.reward for r in report.results), 1)


def test_a_continued_pilot_keeps_counting_steps_and_records_its_lessons(lessons):
    folder, _ = lessons
    first, second = load_manifest("first", folder), load_manifest("second", folder)
    assert second["steps"] == first["steps"] + 2 * 2048
    assert second["start_from"] == "first" and second["stage"]["name"] == "Anywhere"
    # Tested once at the start, then every checkpoint_every steps counted from there.
    assert [test["steps"] for test in second["tests"]] == [first["steps"], second["steps"]]
    assert second["lessons"] == [{"stage": "Gentle", "steps": first["steps"]},
                                 {"stage": "Anywhere", "steps": second["steps"]}]


def test_a_pilot_saved_before_the_fix_has_its_last_lesson_end_at_the_kept_network():
    from train import lessons

    # Like worlds2-s0's parent: kept the 958,464 checkpoint, but recorded where it stopped.
    old = {"stage": {"name": "Worlds"}, "steps": 1_007_616, "kept": 958_464,
           "lessons": [{"stage": "Worlds", "steps": 1_007_616}]}
    assert lessons(old) == [{"stage": "Worlds", "steps": 958_464}]
    assert old["lessons"] == [{"stage": "Worlds", "steps": 1_007_616}]   # Not changed.


def test_a_pilot_trained_from_scratch_has_one_lesson(trained):
    manifest = load_manifest("tiny", trained)
    assert manifest["start_from"] is None
    assert manifest["lessons"] == [{"stage": "Gentle", "steps": manifest["steps"]}]


def test_a_continued_pilot_keeps_the_saved_ppo_settings(lessons):
    folder, _ = lessons
    assert load_manifest("second", folder)["ppo"] == {"batch_size": 128}
    assert TrainedPilot("second", folder).model.batch_size == 128


def test_the_pilot_it_started_from_is_left_as_it_was(lessons):
    folder, before = lessons
    assert (pilot_folder("first", folder) / "model.zip").read_bytes() == before
    assert load_manifest("first", folder)["stage"]["name"] == "Gentle"


def test_the_continued_network_really_learned(lessons):
    folder, _ = lessons
    first = TrainedPilot("first", folder).model.policy.state_dict()
    second = TrainedPilot("second", folder).model.policy.state_dict()
    assert any(not torch.equal(first[key], second[key]) for key in first)


def refuse_to_learn(monkeypatch):
    import train as train_module

    def no_training(*args, **kwargs):
        raise AssertionError("training started despite the problem")

    monkeypatch.setattr(train_module.PPO, "learn", no_training)


def test_starting_from_a_missing_pilot_fails_before_training(tmp_path, monkeypatch):
    refuse_to_learn(monkeypatch)
    with pytest.raises(FileNotFoundError):
        train("next", BUILTIN_STAGES["Anywhere"], steps=2048, envs=1, folder=tmp_path,
              quiet=True, start_from="nobody")


def test_a_pilot_cant_continue_into_its_own_name(lessons, monkeypatch):
    # With --overwrite, the old folder (the very network to start from) would be deleted.
    folder, _ = lessons
    refuse_to_learn(monkeypatch)
    with pytest.raises(ValueError):
        train("first", BUILTIN_STAGES["Anywhere"], steps=2048, envs=1, folder=folder,
              quiet=True, overwrite=True, start_from="first")
    assert (pilot_folder("first", folder) / "model.zip").exists()


def test_a_pilot_that_sees_other_features_cant_continue(lessons, tmp_path, monkeypatch):
    folder, _ = lessons
    manifest = load_manifest("first", folder)
    manifest["name"], manifest["feature_names"] = "older", manifest["feature_names"][:-1]
    save_pilot(TrainedPilot("first", folder).model, manifest, tmp_path)
    refuse_to_learn(monkeypatch)
    with pytest.raises(ValueError):
        train("next", BUILTIN_STAGES["Anywhere"], steps=2048, envs=1, folder=tmp_path,
              quiet=True, start_from="older")


def test_start_from_on_the_command_line():
    assert parse_arguments(["--name", "b"]).start_from is None
    assert parse_arguments(["--name", "b", "--start-from", "a"]).start_from == "a"
