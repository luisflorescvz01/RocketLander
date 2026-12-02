"""Compare trained pilots: how fast each one learned, and how well it flies in the end.

Run it with:  .\\.venv\\Scripts\\python.exe experiments.py b64-s0 b256-s0 b1024-s0
All options:  .\\.venv\\Scripts\\python.exe experiments.py --help

It reads each pilot's checkpoint tests from its manifest (the learning curve), then gives
every pilot the same final exam: many fresh starts it has never seen, all from one seed.
With --every-stage, it also flies every pilot on every built-in stage, to see how far its
skills carry beyond the stages it trained on (generalization). With --gravity-sweep, it
flies every pilot on Gentle's starts at gravities inside and outside its training range.
"""

import argparse

from evaluate import compare, evaluate
from pilot_store import load_manifest
from pilots import TrainedPilot
from physics import StartSettings
from stage_store import find_stage, stage_names
from stages import BUILTIN_STAGES, Stage, is_range
from train import lessons

EXAM_SEED = 2000             # Neither training (0, 1, ...) nor checkpoint tests (1000) use it.


def landed_by(manifest, steps):
    """The landing rate of the last checkpoint test at or before `steps`, or None (no test
    yet, or the pilot's training had ended before `steps`)."""
    if steps > manifest["steps"]:
        return None
    tests = [test for test in manifest["tests"] if test["steps"] <= steps]
    return tests[-1]["landed"] if tests else None


def learning_curves(names, marks):
    """Print one row per pilot: its checkpoint landing rate at each mark (in steps)."""
    print(f"{'landed (checkpoints)':<22}" + "".join(f"{mark // 1000:>6}k" for mark in marks)
          + f"{'minutes':>9}")
    for name in names:
        manifest = load_manifest(name)
        cells = []
        for mark in marks:
            landed = landed_by(manifest, mark)
            cells.append("     -" if landed is None else f"{landed:>6.0%}")
        minutes = manifest["training_seconds"] / 60
        print(f"{name:<22}" + " ".join(cells) + f"{minutes:>9.1f}")


def final_exam(names, episodes):
    """Print each pilot's result on `episodes` fresh starts from its own training stage."""
    print(f"\n{'final exam':<22}{'landed':>8}{'crashed':>9}{'reward':>9}"
          f"{'touchdown':>11}{'fuel':>7}")
    for name in names:
        manifest = load_manifest(name)
        stage = Stage.from_dict(manifest["stage"])
        report = evaluate(TrainedPilot(name), stage, episodes, EXAM_SEED)
        landings = report.landings()
        reward = report.mean(result.reward for result in report.results)
        touchdown = report.mean(result.touchdown_speed for result in landings)
        fuel = report.mean(result.fuel_used for result in landings)
        print(f"{name:<22}{report.rate('landed'):>8.0%}{report.rate('crashed'):>9.0%}"
              f"{reward:>+9.1f}" + (f"{touchdown:>9.1f} m/s{fuel:>5.1f} kg" if landings else ""))


def trained_stages(manifest):
    """The names of every stage a pilot's network trained on, in any of its lessons."""
    return {lesson["stage"] for lesson in lessons(manifest)}


def stage_cell(landed, trained):
    """One table cell: the landing rate, starred on a stage the pilot trained on."""
    return f"{landed:.0%}" + ("*" if trained else " ")


def every_stage(names, episodes):
    """Print each pilot's landing rate on every stage (built-in and saved), on the exam's
    starts."""
    stages = stage_names()
    reports = compare(names, stages, episodes, EXAM_SEED)
    print(f"\n{'landed, every stage':<22}" + "".join(f"{name:>9} " for name in stages))
    for name in names:
        trained = trained_stages(load_manifest(name))
        cells = [stage_cell(reports[(name, stage)].rate("landed"), stage in trained)
                 for stage in stages]
        print(f"{name:<22}" + "".join(f"{cell:>10}" for cell in cells))
    print(f"{'':<22}* a stage the pilot trained on")


# Gravities for the sweep, m/s²: below the Moon, the Moon, between, Mars, between, Earth,
# and heavier than Earth (the engine can still lift a full rocket at 15: thrust/weight 1.3).
SWEEP_GRAVITIES = [1.0, 1.62, 2.5, 3.71, 5.0, 7.5, 9.81, 12.0, 15.0]


def stage_or_none(name):
    """A stage by name (built-in or saved), or None if there's none by that name anymore."""
    try:
        return find_stage(name)
    except (FileNotFoundError, ValueError):
        return None


def gravity_ranges(manifest):
    """The (low, high) gravity ranges a pilot trained in, one per lesson."""
    stages = [stage_or_none(lesson["stage"]) for lesson in lessons(manifest)]
    # The manifest's own stage is saved in full, even if it isn't a built-in one.
    stages[-1] = Stage.from_dict(manifest["stage"])
    ranges = []
    for stage in stages:
        if stage is None:
            continue             # An older lesson on a stage that no longer exists.
        # A stage that doesn't set the gravity keeps the default: Earth's.
        gravity = stage.values.get("gravity", StartSettings().gravity)
        ranges.append(tuple(gravity) if is_range(gravity) else (gravity, gravity))
    return ranges


def seen_gravity(gravity, ranges):
    """True if training covered this gravity, so the sweep tests what the pilot knows; False
    if it's new (outside every range), so the sweep tests generalization."""
    return any(low - 1e-9 <= gravity <= high + 1e-9 for low, high in ranges)


def sweep_stage(gravity):
    """Gentle's starts, on a world with this gravity."""
    return Stage(f"g={gravity}", {**BUILTIN_STAGES["Gentle"].values, "gravity": gravity})


def gravity_sweep(names, episodes):
    """Print each pilot's landing rate on Gentle starts at every sweep gravity."""
    print(f"\n{'landed, by gravity':<22}" + "".join(f"{g:>7.2f} " for g in SWEEP_GRAVITIES))
    for name in names:
        ranges = gravity_ranges(load_manifest(name))
        pilot = TrainedPilot(name)
        cells = [stage_cell(evaluate(pilot, sweep_stage(g), episodes, EXAM_SEED).rate("landed"),
                            seen_gravity(g, ranges)) for g in SWEEP_GRAVITIES]
        print(f"{name:<22}" + "".join(f"{cell:>8}" for cell in cells), flush=True)
    print(f"{'':<22}* a gravity inside the pilot's training range")


def main():
    parser = argparse.ArgumentParser(description="Compare trained pilots.")
    parser.add_argument("names", nargs="+", help="the pilots to compare")
    parser.add_argument("--episodes", type=int, default=200,
                        help="fresh starts in the final exam (200)")
    parser.add_argument("--every-stage", action="store_true",
                        help="also fly every pilot on every stage, built-in and saved")
    parser.add_argument("--gravity-sweep", action="store_true",
                        help="also fly every pilot at gravities from 1 to 15 m/s²")
    args = parser.parse_args()
    last = max(load_manifest(name)["steps"] for name in args.names)
    # Every 100k steps, then the very end (PPO's whole rounds can go a little past the goal).
    marks = list(range(100_000, last + 1, 100_000))
    if not marks or marks[-1] != last:     # Short runs (under 100k) have only the end.
        marks.append(last)
    learning_curves(args.names, marks)
    final_exam(args.names, args.episodes)
    if args.every_stage:
        every_stage(args.names, args.episodes)
    if args.gravity_sweep:
        gravity_sweep(args.names, args.episodes)


if __name__ == "__main__":
    main()
