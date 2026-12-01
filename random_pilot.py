"""A pilot that presses random buttons: the simplest possible test of the environment.

Run it with:  .\\.venv\\Scripts\\python.exe random_pilot.py
Later, every trained pilot has to do better than this one.
"""

from collections import Counter

from rocket_env import RocketLanderEnv

EPISODES = 20
SEED = 0


def main():
    env = RocketLanderEnv()
    # The action space has its own random generator: seeding it makes the "random" pilot
    # press exactly the same buttons every run, so results can be compared.
    env.action_space.seed(SEED)
    outcomes = Counter()          # A dictionary that counts: outcomes["crashed"] += 1.

    print(f"{'episode':>7}  {'outcome':<14}{'decisions':>9}{'time':>8}{'fuel':>8}")
    for episode in range(EPISODES):
        observation, info = env.reset(seed=SEED + episode)
        decisions = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = env.action_space.sample()          # The "pilot": a random action.
            observation, reward, terminated, truncated, info = env.step(action)
            decisions = decisions + 1
        outcomes[info["outcome"]] += 1
        print(f"{episode:>7}  {info['outcome']:<14}{decisions:>9}{info['time']:>7.1f}s"
              f"{info['fuel']:>6.1f}kg")

    print("\nOut of", EPISODES, "episodes:")
    for outcome, count in outcomes.most_common():
        print(f"  {outcome:<14}{count:>3}")


if __name__ == "__main__":
    main()
