"""Train a pilot with PPO (Stable-Baselines3) and save it in pilots/<name>/.

Run it with:  .\\.venv\\Scripts\\python.exe train.py --name RL-01 --stage Gentle
All options:  .\\.venv\\Scripts\\python.exe train.py --help
"""

import argparse
import dataclasses
import time
from collections import Counter, deque
from datetime import datetime

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from pilot_store import PILOTS_FOLDER, check_name, pilot_folder, save_pilot
from rewards import Rewards
from rocket_env import DEFAULT_FEATURES, RocketLanderEnv
from stages import BUILTIN_STAGES

RECENT_EPISODES = 100        # Progress reports average over this many latest episodes.


class Progress(BaseCallback):
    """Prints how training is going a few times per run.

    Stable-Baselines3 calls _on_step() after every step of the parallel rockets, with the
    latest rewards, "done" flags and info dictionaries in self.locals.
    """

    def __init__(self, total_steps, reports=20):
        super().__init__()
        self.every = max(1, total_steps // reports)
        self.next_report = self.every
        self.outcomes = deque(maxlen=RECENT_EPISODES)    # A list that forgets its oldest.
        self.returns = deque(maxlen=RECENT_EPISODES)
        self.start = time.perf_counter()

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.outcomes.append(info["outcome"])
                # make_vec_env wraps each rocket in a Monitor, which adds the episode's
                # total reward to the info of its last step.
                self.returns.append(info["episode"]["r"])
        if self.num_timesteps >= self.next_report:
            self.next_report = self.next_report + self.every
            self._report()
        return True                  # False would stop the training early.

    def _report(self):
        seconds = time.perf_counter() - self.start
        if not self.outcomes:
            print(f"{self.num_timesteps:>9,} steps  {seconds:6.0f} s  (no finished episodes yet)")
            return
        counts = Counter(self.outcomes)
        landed = counts["landed"] / len(self.outcomes)
        crashed = counts["crashed"] / len(self.outcomes)
        average = sum(self.returns) / len(self.returns)
        print(f"{self.num_timesteps:>9,} steps  {seconds:6.0f} s   reward {average:+7.1f}   "
              f"landed {landed:4.0%}   crashed {crashed:4.0%}")


def train(name, stage, steps, seed=0, envs=8, folder=PILOTS_FOLDER, overwrite=False, quiet=False):
    """Train a new pilot and save it. Returns the folder it was saved in."""
    check_name(name)
    if pilot_folder(name, folder).exists() and not overwrite:
        # Check before training, not after: no one wants to lose an hour to a name clash.
        raise FileExistsError(f"A pilot called {name!r} already exists (use --overwrite)")
    torch.set_num_threads(1)         # Small networks: one thread is fastest.

    # Several rockets fly at once, each with its own seed; PPO learns from all of them.
    env = make_vec_env(lambda: RocketLanderEnv(stage), n_envs=envs, seed=seed)
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0)
    started = time.perf_counter()
    model.learn(steps, callback=None if quiet else Progress(steps))
    seconds = time.perf_counter() - started

    manifest = {
        "name": name,
        "algorithm": "PPO",
        "environment": "RocketLander-v0",
        "feature_names": list(DEFAULT_FEATURES),
        "stage": stage.to_dict(),
        "rewards": dataclasses.asdict(Rewards()),
        # PPO learns in whole rounds (2,048 decisions x the number of rockets), so it can
        # do a little more than asked: record what it really did.
        "steps": int(model.num_timesteps),
        "seed": seed,
        "parallel_rockets": envs,
        "training_seconds": round(seconds, 1),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    return save_pilot(model, manifest, folder, overwrite)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a pilot with PPO.")
    parser.add_argument("--name", required=True, help="the new pilot's name, like RL-01")
    parser.add_argument("--stage", choices=sorted(BUILTIN_STAGES), default="Gentle",
                        help="where training episodes start (Gentle)")
    parser.add_argument("--steps", type=int, default=500_000,
                        help="how many decisions to learn from, in total (500000)")
    parser.add_argument("--seed", type=int, default=0, help="the same seed trains the same pilot (0)")
    parser.add_argument("--envs", type=int, default=8, help="rockets flying at once (8)")
    parser.add_argument("--overwrite", action="store_true", help="replace a pilot with this name")
    return parser.parse_args()


def main():
    args = parse_arguments()
    print(f"Training {args.name!r} on stage {args.stage!r}: {args.steps:,} steps, "
          f"{args.envs} rockets at once, seed {args.seed}\n")
    try:
        folder = train(args.name, BUILTIN_STAGES[args.stage], args.steps, args.seed, args.envs,
                       overwrite=args.overwrite)
    except (FileExistsError, ValueError) as problem:
        # SystemExit with a text prints just that text and stops: no long traceback.
        raise SystemExit(f"Can't train: {problem}")
    print(f"\nSaved in {folder}")


if __name__ == "__main__":
    main()
