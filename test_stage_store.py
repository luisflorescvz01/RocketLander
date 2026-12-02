"""Automated checks for saving your own stages, and using them in every command.

Every test works in pytest's tmp_path: a fresh, empty folder. Your real stages/ folder is
never touched.
"""

import argparse
import json
import sys

import pytest

import evaluate
import random_pilot
import train
from experiments import gravity_ranges
from stage_store import (
    all_stages, delete_stage, find_stage, list_stages, load_stage, save_stage, stage_argument,
    stage_names, stage_path,
)
from stages import BUILTIN_STAGES, Stage

CANYON = Stage("Canyon", {"height": (40, 90), "x": (-35, -20), "gravity": 5.0})


# --- Saving and loading ------------------------------------------------------------------------

def test_a_saved_stage_comes_back_the_same(tmp_path):
    save_stage(CANYON, tmp_path)
    assert load_stage("Canyon", tmp_path) == CANYON
    assert (tmp_path / "Canyon.json").exists()


def test_saved_stages_are_listed_after_the_built_in_ones(tmp_path):
    save_stage(Stage("Zigzag", {"x": 5}), tmp_path)
    save_stage(CANYON, tmp_path)
    assert list_stages(tmp_path) == ["Canyon", "Zigzag"]
    assert list(all_stages(tmp_path)) == list(BUILTIN_STAGES) + ["Canyon", "Zigzag"]
    assert stage_names(tmp_path) == list(all_stages(tmp_path))


def test_saved_stages_are_in_alphabetical_order_whatever_the_capitals(tmp_path):
    for name in ("Beta", "alpha", "Gamma"):
        save_stage(Stage(name, {"x": 1}), tmp_path)
    assert list_stages(tmp_path) == ["alpha", "Beta", "Gamma"]


def test_nothing_saved_yet_means_no_saved_stages(tmp_path):
    assert list_stages(tmp_path / "not-made-yet") == []


def test_a_stage_isnt_replaced_by_accident(tmp_path):
    save_stage(CANYON, tmp_path)
    with pytest.raises(FileExistsError):
        save_stage(Stage("Canyon", {"x": 1}), tmp_path)
    save_stage(Stage("Canyon", {"x": 1}), tmp_path, overwrite=True)    # Asked for: fine.
    assert load_stage("Canyon", tmp_path).values == {"x": 1}


@pytest.mark.parametrize("name", list(BUILTIN_STAGES))
def test_the_built_in_names_are_taken(name, tmp_path):
    with pytest.raises(ValueError, match="built-in"):
        save_stage(Stage(name, {"x": 1}), tmp_path)


@pytest.mark.parametrize("name", ["", "two words", "../escape", "dot.name", "X" * 33])
def test_names_that_would_make_odd_files_are_refused(name, tmp_path):
    with pytest.raises(ValueError):
        stage_path(name, tmp_path)


def test_deleting_a_stage(tmp_path):
    save_stage(CANYON, tmp_path)
    delete_stage("Canyon", tmp_path)
    assert list_stages(tmp_path) == []
    with pytest.raises(FileNotFoundError):
        delete_stage("Canyon", tmp_path)
    with pytest.raises(ValueError):
        delete_stage("Gentle", tmp_path)          # The built-in ones stay.


def test_a_file_with_bad_values_says_so(tmp_path):
    data = CANYON.to_dict()
    data["values"]["height"] = [90, 40]           # Backwards: edited by hand, say.
    (tmp_path / "Canyon.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="backwards"):
        find_stage("Canyon", tmp_path)            # Its own error, not "not found".


def test_a_file_must_hold_the_stage_its_named_after(tmp_path):
    (tmp_path / "Canyon.json").write_text(json.dumps(Stage("Other").to_dict()))
    with pytest.raises(ValueError, match="Other"):
        load_stage("Canyon", tmp_path)


# --- Finding a stage by name -------------------------------------------------------------------

def test_a_stage_is_found_by_name_built_in_or_saved(tmp_path):
    save_stage(CANYON, tmp_path)
    assert find_stage("Gentle", tmp_path) is BUILTIN_STAGES["Gentle"]
    assert find_stage("Canyon", tmp_path) == CANYON
    for missing in ("Nowhere", "my stage"):
        with pytest.raises(FileNotFoundError):
            find_stage(missing, tmp_path)


def test_a_wrong_stage_on_the_command_line_lists_the_right_ones(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                   # Where the commands look: ./stages/.
    save_stage(CANYON)
    assert stage_argument("Canyon") == CANYON
    with pytest.raises(argparse.ArgumentTypeError, match="Classic, Gentle.*Canyon"):
        stage_argument("Nowhere")


# --- Every command takes saved stages ----------------------------------------------------------

@pytest.fixture
def canyon_here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_stage(CANYON)
    return tmp_path


def test_train_takes_a_saved_stage(canyon_here):
    assert train.parse_arguments(["--name", "x", "--stage", "Canyon"]).stage == CANYON
    assert train.parse_arguments(["--name", "x"]).stage is BUILTIN_STAGES["Gentle"]


def test_evaluate_flies_a_saved_stage(canyon_here, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--pilot", "autopilot", "--stage",
                                      "Canyon", "--episodes", "2"])
    evaluate.main()
    assert "'Canyon'" in capsys.readouterr().out


def test_comparing_includes_saved_stages(canyon_here):
    reports = evaluate.compare(["engine-off"], ["Gentle", "Canyon"], episodes=1)
    assert reports[("engine-off", "Canyon")].results[0].start.gravity == 5.0


def test_the_random_pilot_flies_a_saved_stage(canyon_here, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["random_pilot.py", "--stage", "Canyon", "--episodes", "1"])
    random_pilot.main()
    assert capsys.readouterr().out.startswith("Stage Canyon")


def test_a_lesson_on_a_saved_stage_counts_its_gravity(canyon_here):
    manifest = {"stage": BUILTIN_STAGES["Gentle"].to_dict(), "steps": 2,
                "lessons": [{"stage": "Canyon", "steps": 1}, {"stage": "Gentle", "steps": 2}]}
    assert gravity_ranges(manifest) == [(5.0, 5.0), (9.81, 9.81)]
