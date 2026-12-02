"""Automated checks for experiments.py: comparing trained pilots.

Most checks use small hand-made manifests, so they need no training. The last one trains two
tiny pilots and runs the whole command, to check the pieces still work together.
"""

import sys

import torch

from ai import experiments
from ai.experiments import (SWEEP_GRAVITIES, gravity_ranges, landed_by, seen_gravity,
                         stage_cell, sweep_stage, trained_stages)
from sim.stages import BUILTIN_STAGES, Stage
from ai.train import train

torch.set_num_threads(1)


# --- Learning curves and tables -----------------------------------------------------------------------

def test_a_learning_curve_reads_the_last_checkpoint_before_each_mark():
    manifest = {"tests": [{"steps": 65_536, "landed": 0.0}, {"steps": 114_688, "landed": 0.3},
                          {"steps": 212_992, "landed": 0.8}], "steps": 212_992}
    assert landed_by(manifest, 50_000) is None          # No checkpoint yet.
    assert landed_by(manifest, 100_000) == 0.0
    assert landed_by(manifest, 200_000) == 0.3          # 212,992 comes after 200k.
    assert landed_by(manifest, 212_992) == 0.8
    assert landed_by(manifest, 300_000) is None         # Training had already ended.


def test_the_stages_a_pilot_trained_on_include_every_lesson():
    # A pilot saved before lessons were recorded: only its own stage.
    assert trained_stages({"stage": {"name": "Gentle"}, "steps": 1000}) == {"Gentle"}
    curriculum = {"stage": {"name": "Anywhere"}, "steps": 2000,
                  "lessons": [{"stage": "Gentle", "steps": 1000},
                              {"stage": "Anywhere", "steps": 2000}]}
    assert trained_stages(curriculum) == {"Gentle", "Anywhere"}


def test_stages_a_pilot_trained_on_are_starred():
    assert stage_cell(0.97, trained=True) == "97%*"
    assert stage_cell(0.5, trained=False) == "50% "     # Same width, so columns line up.


def manifest_for(*stage_names):
    """A minimal manifest for a pilot that trained on these stages, in order."""
    return {"stage": BUILTIN_STAGES[stage_names[-1]].to_dict(), "steps": len(stage_names),
            "lessons": [{"stage": name, "steps": i + 1} for i, name in enumerate(stage_names)]}


def test_the_gravity_range_a_pilot_trained_in_comes_from_its_stages():
    assert gravity_ranges(manifest_for("Gentle")) == [(9.81, 9.81)]     # Earth, by default.
    assert gravity_ranges(manifest_for("Moon")) == [(1.62, 1.62)]
    assert gravity_ranges(manifest_for("Gentle", "Worlds")) == [(9.81, 9.81), (1.62, 9.81)]


def test_a_stage_that_isnt_built_in_is_read_from_the_manifest():
    # A player's own stage (later, from the Training Lab) is saved in full in the manifest.
    heavy = Stage("Heavy", {"gravity": (9.81, 12.0)})
    manifest = {"stage": heavy.to_dict(), "steps": 1,
                "lessons": [{"stage": "Heavy", "steps": 1}]}
    assert gravity_ranges(manifest) == [(9.81, 12.0)]


def test_a_gravity_is_seen_only_inside_a_training_range():
    worlds = [(1.62, 9.81)]
    assert seen_gravity(1.62, worlds) and seen_gravity(5.0, worlds) and seen_gravity(9.81, worlds)
    assert not seen_gravity(1.0, worlds) and not seen_gravity(12.0, worlds)
    assert seen_gravity(3.71, [(9.81, 9.81), (3.71, 3.71)])     # Any lesson counts.


def test_the_sweep_flies_gentle_starts_at_one_gravity():
    stage = sweep_stage(12.0)
    assert stage.values["gravity"] == 12.0
    assert {name: value for name, value in stage.values.items() if name != "gravity"} == \
        BUILTIN_STAGES["Gentle"].values


def test_the_sweep_reaches_beyond_the_worlds_range_on_both_sides():
    assert min(SWEEP_GRAVITIES) < 1.62 and max(SWEEP_GRAVITIES) > 9.81
    for gravity in SWEEP_GRAVITIES:
        sweep_stage(gravity)                          # Each one is a valid stage.


# --- The whole command ---------------------------------------------------------------------------

def test_the_whole_comparison_runs_on_freshly_trained_pilots(tmp_path, monkeypatch, capsys):
    # Train in an empty folder, exactly where the commands look: ./pilots/. Then continue the
    # first pilot on Worlds, and compare both with every table experiments.py can print.
    monkeypatch.chdir(tmp_path)
    for name, stage, start_from in [("first", "Gentle", None), ("next", "Worlds", "first")]:
        train(name, BUILTIN_STAGES[stage], steps=2048, envs=1, quiet=True, test_episodes=2,
              start_from=start_from)
    monkeypatch.setattr(sys, "argv", ["experiments.py", "first", "next", "--episodes", "2",
                                      "--every-stage", "--gravity-sweep"])
    experiments.main()
    lines = capsys.readouterr().out.splitlines()

    def row(table, name):
        """The row for `name` in the table whose title line starts with `table`."""
        top = next(i for i, line in enumerate(lines) if line.startswith(table))
        return next(line for line in lines[top:] if line.startswith(name)).split()

    assert len(row("landed (checkpoints)", "next")) == len(row("landed (checkpoints)", "first"))
    assert row("final exam", "next")[1].endswith("%")
    # Every stage: "first" trained on Gentle; "next" on Gentle, then Worlds.
    stages = list(BUILTIN_STAGES)
    starred = {name: [stages[i] for i, cell in enumerate(row("landed, every stage", name)[1:])
                      if cell.endswith("*")] for name in ("first", "next")}
    assert starred == {"first": ["Gentle"], "next": ["Gentle", "Worlds"]}
    # The sweep: Earth only for "first"; every gravity from the Moon to Earth for "next".
    sweep = {name: [g for g, cell in zip(SWEEP_GRAVITIES, row("landed, by gravity", name)[1:])
                    if cell.endswith("*")] for name in ("first", "next")}
    assert sweep == {"first": [9.81], "next": [g for g in SWEEP_GRAVITIES if 1.62 <= g <= 9.81]}
