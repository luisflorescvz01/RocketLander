"""Compare trained pilots: how fast each one learned, and how well it flies in the end.

Run it with:  .\\.venv\\Scripts\\python.exe experiments.py b64-s0 b256-s0 b1024-s0
All options:  .\\.venv\\Scripts\\python.exe experiments.py --help

It reads each pilot's checkpoint tests from its manifest (the learning curve), then gives
every pilot the same final exam: many fresh starts it has never seen, all from one seed.
With --every-stage, it also flies every pilot on every built-in stage, to see how far its
skills carry beyond the stages it trained on (generalization).
"""

import argparse

from evaluate import compare, evaluate
from pilot_store import load_manifest
from pilots import TrainedPilot
from stages import BUILTIN_STAGES, Stage
from train import lessons

EXAM_SEED = 2000             # Neither training (0, 1, ...) nor checkpoint tests (1000) use it.


def landed_by(manifest, steps):
    """The landing rate of the last checkpoint test at or before `steps`, or None."""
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
    """Print each pilot's landing rate on every built-in stage, on the exam's starts."""
    stage_names = list(BUILTIN_STAGES)
    reports = compare(names, stage_names, episodes, EXAM_SEED)
    print(f"\n{'landed, every stage':<22}" + "".join(f"{name:>9} " for name in stage_names))
    for name in names:
        trained = trained_stages(load_manifest(name))
        cells = [stage_cell(reports[(name, stage)].rate("landed"), stage in trained)
                 for stage in stage_names]
        print(f"{name:<22}" + "".join(f"{cell:>10}" for cell in cells))
    print(f"{'':<22}* a stage the pilot trained on")


def main():
    parser = argparse.ArgumentParser(description="Compare trained pilots.")
    parser.add_argument("names", nargs="+", help="the pilots to compare")
    parser.add_argument("--episodes", type=int, default=200,
                        help="fresh starts in the final exam (200)")
    parser.add_argument("--every-stage", action="store_true",
                        help="also fly every pilot on every built-in stage")
    args = parser.parse_args()
    last = max(load_manifest(name)["steps"] for name in args.names)
    # Every 100k steps, then the very end (PPO's whole rounds can go a little past the goal).
    marks = list(range(100_000, last + 1, 100_000))
    if marks[-1] != last:
        marks.append(last)
    learning_curves(args.names, marks)
    final_exam(args.names, args.episodes)
    if args.every_stage:
        every_stage(args.names, args.episodes)


if __name__ == "__main__":
    main()
