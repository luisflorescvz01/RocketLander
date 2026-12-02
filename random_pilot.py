"""A pilot that presses random buttons: the simplest possible test of the environment.

Run it with:  .\\.venv\\Scripts\\python.exe random_pilot.py
Watch it fly: .\\.venv\\Scripts\\python.exe random_pilot.py --watch --stage Anywhere
All options:  .\\.venv\\Scripts\\python.exe random_pilot.py --help
Later, every trained pilot has to do better than this one.
"""

import argparse
from collections import Counter

from rocket_env import RocketLanderEnv
from stage_store import stage_argument

RESULT_SECONDS = 1.5         # When watching: how long each episode's result stays on screen.


def parse_arguments():
    """Read the options typed after the script's name, like --watch or --episodes 5."""
    parser = argparse.ArgumentParser(description="Fly the rocket with random actions.")
    parser.add_argument("--episodes", type=int, default=20, help="how many episodes (20)")
    parser.add_argument("--seed", type=int, default=0, help="the same seed repeats a run (0)")
    parser.add_argument("--stage", type=stage_argument, default="Classic",
                        help="where episodes start: a built-in stage, or one you saved (Classic)")
    parser.add_argument("--watch", action="store_true", help="show the flights in a window")
    return parser.parse_args()


def main():
    args = parse_arguments()
    env = RocketLanderEnv(args.stage,
                          render_mode="human" if args.watch else None)
    # The action space has its own random generator: seeding it makes the "random" pilot
    # press exactly the same buttons every run, so results can be compared.
    env.action_space.seed(args.seed)
    outcomes = Counter()          # A dictionary that counts: outcomes["crashed"] += 1.

    print(f"Stage {args.stage.name}, seed {args.seed}")
    print(f"{'episode':>7}  {'outcome':<14}{'decisions':>9}{'time':>8}{'fuel':>8}")
    # Seed only the first reset: the stage then draws a new start for every episode, and
    # the whole series repeats exactly with the same seed.
    observation, info = env.reset(seed=args.seed)
    for episode in range(args.episodes):
        if episode > 0:
            observation, info = env.reset()
        decisions = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = env.action_space.sample()          # The "pilot": a random action.
            observation, reward, terminated, truncated, info = env.step(action)
            decisions = decisions + 1
        outcomes[info["outcome"]] += 1
        print(f"{episode:>7}  {info['outcome']:<14}{decisions:>9}{info['time']:>7.1f}s"
              f"{info['fuel']:>6.1f}kg")
        if args.watch:
            # Keep the result on screen for a moment: each render() waits one 1/20 s frame.
            for _ in range(round(RESULT_SECONDS * env.metadata["render_fps"])):
                env.render()
    env.close()

    print(f"\nOut of {args.episodes} episodes:")
    for outcome, count in outcomes.most_common():
        print(f"  {outcome:<14}{count:>3}")


if __name__ == "__main__":
    main()
