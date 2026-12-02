"""Measure a pilot fairly: many episodes from a stage, the same starts for every pilot.

Run it with:  .\\.venv\\Scripts\\python.exe evaluate.py --pilot random --stage Gentle
Compare all:  .\\.venv\\Scripts\\python.exe evaluate.py --compare
All options:  .\\.venv\\Scripts\\python.exe evaluate.py --help
"""

import argparse
import time
from dataclasses import dataclass

from physics import StartSettings
from pilot_store import PILOTS_FOLDER, list_pilots
from pilots import Autopilot, EngineOffPilot, RandomPilot, TrainedPilot
from rocket_env import RocketLanderEnv
from stage_store import find_stage, stage_argument, stage_names

OUTCOMES = ("landed", "off_pad", "crashed", "out_of_bounds", "timeout")   # Best first.

# Pilots the command line can choose, by name. Each entry builds a fresh pilot.
PILOTS = {
    "autopilot": Autopilot,
    "random": lambda: RandomPilot(seed=0),
    "engine-off": EngineOffPilot,
}


@dataclass
class EpisodeResult:
    """How one episode went."""
    start: StartSettings         # Where it began.
    outcome: str                 # One of OUTCOMES.
    time: float                  # Simulated seconds until the outcome, s.
    fuel_used: float             # kg.
    touchdown_speed: float       # Fastest a foot hit the ground, m/s (None: never touched).
    pad_offset: float            # Stance center to pad center at the end, m.
    reward: float                # The episode's total reward (its "return").


@dataclass
class Report:
    """All episodes of one evaluation, plus the numbers that sum them up."""
    pilot: str
    stage: str
    seed: int
    results: list

    def count(self, outcome):
        return sum(1 for result in self.results if result.outcome == outcome)

    def rate(self, outcome):
        """The share of episodes (0 to 1) that ended this way."""
        return self.count(outcome) / len(self.results)

    def landings(self):
        return [result for result in self.results if result.outcome == "landed"]

    def mean(self, values):
        """The average, or None if there's nothing to average (no landings, say)."""
        values = list(values)
        return sum(values) / len(values) if values else None


class Episode:
    """One episode, flown one decision at a time, so it can be paused between decisions."""

    def __init__(self, env, pilot, seed=None):
        self.env, self.pilot = env, pilot
        self.observation, _ = env.reset(seed=seed)
        pilot.reset()
        self.start = env.rocket.settings
        self.total = 0.0
        self.result = None       # Its EpisodeResult, once it has ended.

    def decide(self):
        """One decision: the pilot acts and the environment flies it."""
        action = self.pilot.act(self.observation)
        self.observation, reward, terminated, truncated, info = self.env.step(action)
        self.total = self.total + reward
        if terminated or truncated:
            rocket, start = self.env.rocket, self.start
            self.result = EpisodeResult(start=start, outcome=info["outcome"], time=rocket.time,
                                        fuel_used=start.fuel - rocket.fuel,
                                        touchdown_speed=rocket.impact_speed,
                                        pad_offset=rocket.pad_offset(), reward=self.total)


def run_episode(env, pilot, seed=None):
    """Fly one episode with this pilot. Returns its EpisodeResult."""
    episode = Episode(env, pilot, seed)
    while episode.result is None:
        episode.decide()
    return episode.result


class Evaluation:
    """`episodes` episodes from a stage, flown a little at a time: advance() works for a
    while and then returns, so a window can keep drawing in between. Run to the end, it's
    exactly evaluate() (which uses it).

    Fair comparisons: the environment is seeded once, and only it draws the starts. A
    pilot's own randomness never touches that generator, so with the same seed every pilot
    meets exactly the same series of starts.
    """

    def __init__(self, pilot, stage, episodes=100, seed=0, render_mode=None):
        self.pilot, self.stage, self.episodes, self.seed = pilot, stage, episodes, seed
        self.env = RocketLanderEnv(stage, feature_names=pilot.feature_names,
                                   render_mode=render_mode)
        self.results = []
        self.episode = None      # The one being flown.

    @property
    def done(self):
        return len(self.results) == self.episodes

    @property
    def progress(self):
        """How far along it is, 0 to 1 (by episodes finished)."""
        return len(self.results) / self.episodes

    def advance(self, seconds=None):
        """Fly on: for about `seconds` of real time, or to the end (None). Returns done."""
        deadline = None if seconds is None else time.perf_counter() + seconds
        while not self.done:
            if self.episode is None:
                # Only the first episode seeds the environment.
                self.episode = Episode(self.env, self.pilot,
                                       self.seed if not self.results else None)
            self.episode.decide()
            if self.episode.result is not None:
                self.results.append(self.episode.result)
                self.episode = None
            if deadline is not None and time.perf_counter() >= deadline:
                break
        if self.done:
            self.env.close()
        return self.done

    def report(self):
        """The finished evaluation, as a Report."""
        return Report(pilot=self.pilot.name, stage=getattr(self.stage, "name", "fixed"),
                      seed=self.seed, results=list(self.results))


def evaluate(pilot, stage, episodes=100, seed=0, render_mode=None):
    """Fly `episodes` episodes from `stage`, all at once. Returns a Report."""
    evaluation = Evaluation(pilot, stage, episodes, seed, render_mode)
    evaluation.advance()
    return evaluation.report()


def print_report(report):
    """The report as a short table."""
    total = len(report.results)
    print(f"Pilot {report.pilot!r} on stage {report.stage!r}: {total} episodes, seed {report.seed}")
    for outcome in OUTCOMES:
        count = report.count(outcome)
        bar = "#" * round(30 * count / total)
        print(f"  {outcome:<14}{count:>5}  {report.rate(outcome):>6.1%}  {bar}")
    rewards = [result.reward for result in report.results]
    print(f"  Reward: {report.mean(rewards):+.1f} on average "
          f"(from {min(rewards):+.1f} to {max(rewards):+.1f})")
    landings = report.landings()
    if landings:
        speed = report.mean(result.touchdown_speed for result in landings)
        fuel = report.mean(result.fuel_used for result in landings)
        offset = report.mean(abs(result.pad_offset) for result in landings)
        time = report.mean(result.time for result in landings)
        print(f"  Landings: touchdown {speed:.1f} m/s, {fuel:.1f} kg fuel used, "
              f"{offset:.1f} m from the pad center, {time:.1f} s")
    else:
        print("  No landings.")


def make_pilot(name, folder=PILOTS_FOLDER):
    """A built-in pilot by name, or else a trained pilot saved in <folder>/<name>/."""
    if name in PILOTS:
        return PILOTS[name]()
    return TrainedPilot(name, folder)


def compare(pilot_names, stage_names, episodes=100, seed=0):
    """Every pilot on every stage, on the same starts. Returns {(pilot, stage): Report}."""
    reports = {}
    for pilot_name in pilot_names:
        pilot = make_pilot(pilot_name)           # Loaded once, flown on every stage.
        for stage_name in stage_names:
            reports[(pilot_name, stage_name)] = evaluate(pilot, find_stage(stage_name),
                                                         episodes, seed)
    return reports


def print_comparison(reports, pilot_names, stage_names):
    """Two tables: one row per pilot, one column per stage."""
    width = 16

    def table(title, cell):
        print(f"{title:<16}" + "".join(f"{name:>{width}}" for name in stage_names))
        for pilot_name in pilot_names:
            cells = [cell(reports[(pilot_name, stage_name)]) for stage_name in stage_names]
            print(f"{pilot_name:<16}" + "".join(f"{text:>{width}}" for text in cells))

    table("landed (crashed)",
          lambda report: f"{report.rate('landed'):.0%} ({report.rate('crashed'):.0%})")
    print()
    table("average reward",
          lambda report: f"{report.mean(result.reward for result in report.results):+.1f}")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Measure a pilot over many episodes.")
    parser.add_argument("--pilot", default="random",
                        help=f"which pilot flies: {', '.join(sorted(PILOTS))}, "
                             "or the name of a trained pilot (random)")
    parser.add_argument("--stage", type=stage_argument, default="Gentle",
                        help="where episodes start: a built-in stage, or one you saved (Gentle)")
    parser.add_argument("--episodes", type=int, default=100, help="how many episodes (100)")
    parser.add_argument("--seed", type=int, default=0, help="which series of starts (0)")
    parser.add_argument("--watch", action="store_true", help="show the flights in a window")
    parser.add_argument("--compare", action="store_true",
                        help="every pilot on every stage, in one table")
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.compare:
        pilot_names, stages = list(PILOTS) + list_pilots(), stage_names()
        print(f"{args.episodes} episodes per cell, seed {args.seed}: "
              "the same starts for every pilot.\n")
        reports = compare(pilot_names, stages, args.episodes, args.seed)
        print_comparison(reports, pilot_names, stages)
        return
    try:
        pilot = make_pilot(args.pilot)
    except (FileNotFoundError, ValueError) as problem:
        raise SystemExit(f"Can't evaluate: {problem}")
    report = evaluate(pilot, args.stage, args.episodes, args.seed,
                      render_mode="human" if args.watch else None)
    print_report(report)


if __name__ == "__main__":
    main()
