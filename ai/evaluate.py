"""Measure a pilot fairly: many episodes from a stage, the same starts for every pilot.

Run it with:  .\\.venv\\Scripts\\python.exe -m ai.evaluate --pilot random --stage Gentle
Compare all:  .\\.venv\\Scripts\\python.exe -m ai.evaluate --compare
All options:  .\\.venv\\Scripts\\python.exe -m ai.evaluate --help
"""

import argparse
from dataclasses import dataclass

from sim.physics import StartSettings
from ai.pilot_store import list_pilots
from ai.pilots import Autopilot, EngineOffPilot, RandomPilot, TrainedPilot
from ai.rocket_env import RocketLanderEnv
from sim.stages import BUILTIN_STAGES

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


def run_episode(env, pilot, seed=None):
    """Fly one episode with this pilot. Returns its EpisodeResult."""
    observation, info = env.reset(seed=seed)
    pilot.reset()
    start = env.rocket.settings
    terminated = truncated = False
    total = 0.0
    while not (terminated or truncated):
        observation, reward, terminated, truncated, info = env.step(pilot.act(observation))
        total = total + reward
    rocket = env.rocket
    return EpisodeResult(start=start, outcome=info["outcome"], time=rocket.time,
                         fuel_used=start.fuel - rocket.fuel,
                         touchdown_speed=rocket.impact_speed, pad_offset=rocket.pad_offset(),
                         reward=total)


def evaluate(pilot, stage, episodes=100, seed=0, render_mode=None):
    """Fly `episodes` episodes from `stage`. Returns a Report.

    Fair comparisons: the environment is seeded once, and only it draws the starts. A
    pilot's own randomness never touches that generator, so with the same seed every pilot
    meets exactly the same series of starts.
    """
    env = RocketLanderEnv(stage, feature_names=pilot.feature_names, render_mode=render_mode)
    results = [run_episode(env, pilot, seed=seed if episode == 0 else None)
               for episode in range(episodes)]
    env.close()
    return Report(pilot=pilot.name, stage=getattr(stage, "name", "fixed"), seed=seed,
                  results=results)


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


def make_pilot(name):
    """A built-in pilot by name, or else a trained pilot saved in pilots/<name>/."""
    if name in PILOTS:
        return PILOTS[name]()
    return TrainedPilot(name)


def compare(pilot_names, stage_names, episodes=100, seed=0):
    """Every pilot on every stage, on the same starts. Returns {(pilot, stage): Report}."""
    reports = {}
    for pilot_name in pilot_names:
        pilot = make_pilot(pilot_name)           # Loaded once, flown on every stage.
        for stage_name in stage_names:
            reports[(pilot_name, stage_name)] = evaluate(pilot, BUILTIN_STAGES[stage_name],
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
    parser.add_argument("--stage", choices=sorted(BUILTIN_STAGES), default="Gentle",
                        help="where episodes start (Gentle)")
    parser.add_argument("--episodes", type=int, default=100, help="how many episodes (100)")
    parser.add_argument("--seed", type=int, default=0, help="which series of starts (0)")
    parser.add_argument("--watch", action="store_true", help="show the flights in a window")
    parser.add_argument("--compare", action="store_true",
                        help="every pilot on every stage, in one table")
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.compare:
        pilot_names, stage_names = list(PILOTS) + list_pilots(), list(BUILTIN_STAGES)
        print(f"{args.episodes} episodes per cell, seed {args.seed}: "
              "the same starts for every pilot.\n")
        reports = compare(pilot_names, stage_names, args.episodes, args.seed)
        print_comparison(reports, pilot_names, stage_names)
        return
    try:
        pilot = make_pilot(args.pilot)
    except (FileNotFoundError, ValueError) as problem:
        raise SystemExit(f"Can't evaluate: {problem}")
    report = evaluate(pilot, BUILTIN_STAGES[args.stage], args.episodes, args.seed,
                      render_mode="human" if args.watch else None)
    print_report(report)


if __name__ == "__main__":
    main()
