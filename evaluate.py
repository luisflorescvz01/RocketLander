"""Measure a pilot fairly: many episodes from a stage, the same starts for every pilot.

Run it with:  .\\.venv\\Scripts\\python.exe evaluate.py --pilot random --stage Gentle
All options:  .\\.venv\\Scripts\\python.exe evaluate.py --help
"""

import argparse
from dataclasses import dataclass

from physics import StartSettings
from pilots import Autopilot, EngineOffPilot, RandomPilot
from rocket_env import RocketLanderEnv
from stages import BUILTIN_STAGES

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
    while not (terminated or truncated):
        observation, reward, terminated, truncated, info = env.step(pilot.act(observation))
    rocket = env.rocket
    return EpisodeResult(start=start, outcome=info["outcome"], time=rocket.time,
                         fuel_used=start.fuel - rocket.fuel,
                         touchdown_speed=rocket.impact_speed, pad_offset=rocket.pad_offset())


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


def parse_arguments():
    parser = argparse.ArgumentParser(description="Measure a pilot over many episodes.")
    parser.add_argument("--pilot", choices=sorted(PILOTS), default="random",
                        help="which pilot flies (random)")
    parser.add_argument("--stage", choices=sorted(BUILTIN_STAGES), default="Gentle",
                        help="where episodes start (Gentle)")
    parser.add_argument("--episodes", type=int, default=100, help="how many episodes (100)")
    parser.add_argument("--seed", type=int, default=0, help="which series of starts (0)")
    parser.add_argument("--watch", action="store_true", help="show the flights in a window")
    return parser.parse_args()


def main():
    args = parse_arguments()
    pilot = PILOTS[args.pilot]()
    report = evaluate(pilot, BUILTIN_STAGES[args.stage], args.episodes, args.seed,
                      render_mode="human" if args.watch else None)
    print_report(report)


if __name__ == "__main__":
    main()
