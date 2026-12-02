"""Train a pilot with PPO (Stable-Baselines3) and save it in pilots/<name>/.

Run it with:  .\\.venv\\Scripts\\python.exe train.py --name RL-01 --stage Gentle
Continue it:  .\\.venv\\Scripts\\python.exe train.py --name RL-02 --stage Worlds --start-from RL-01
All options:  .\\.venv\\Scripts\\python.exe train.py --help

Every checkpoint is saved and tested on fixed starts while it trains; the finished pilot's
pilot.json records how it was trained, every test, and its lessons (the stages it trained
on, in order). experiments.py compares finished pilots.
"""

import argparse
import dataclasses
import shutil
import time
from collections import Counter, deque
from datetime import datetime

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from evaluate import OUTCOMES, evaluate
from pilot_store import (
    PILOTS_FOLDER, check_name, lessons, load_manifest, pilot_folder, save_pilot,
)
from pilots import NetworkPilot
from rewards import Rewards
from rocket_env import DEFAULT_FEATURES, RocketLanderEnv
from stage_store import stage_argument

RECENT_EPISODES = 100        # Progress reports average over this many latest episodes.
RUNS_FOLDER = "runs"         # TensorBoard's charts go here, one folder per training run.
CHECKPOINT_NAME = "{:09d}.zip"   # 000065536.zip: zeros in front, so names sort by steps.
EVALUATION_SEED = 1000       # Checkpoints are all tested on the same starts, from this seed:
                             # one the training rockets never use, so they're new to the pilot.


class Progress(BaseCallback):
    """Follows training: prints a few reports per run, and records charts for TensorBoard.

    Stable-Baselines3 calls _on_step() after every step of the parallel rockets, with the
    latest rewards, "done" flags and info dictionaries in self.locals, and _on_rollout_end()
    after each round of flying, just before the networks learn from it.
    """

    def __init__(self, total_steps, envs, reports=20, show=True):
        super().__init__()
        self.show = show
        self.every = max(1, total_steps // reports)
        self.next_report = self.every
        self.outcomes = deque(maxlen=RECENT_EPISODES)    # A list that forgets its oldest.
        self.returns = deque(maxlen=RECENT_EPISODES)
        self.terms = deque(maxlen=RECENT_EPISODES)       # Each episode's reward, by term.
        self.running = [Counter() for _ in range(envs)]  # Terms so far, one per rocket.
        self.start = time.perf_counter()

    def _on_training_start(self):
        # A pilot that continues training starts with steps already done: count from there.
        self.next_report = self.num_timesteps + self.every

    def _on_step(self):
        for rocket, (done, info) in enumerate(zip(self.locals["dones"], self.locals["infos"])):
            self.running[rocket].update(info["reward_terms"])   # Adds up each term.
            if done:
                self.outcomes.append(info["outcome"])
                # make_vec_env wraps each rocket in a Monitor, which adds the episode's
                # total reward to the info of its last step.
                self.returns.append(info["episode"]["r"])
                self.terms.append(self.running[rocket])
                self.running[rocket] = Counter()         # The next episode starts from 0.
        if self.show and self.num_timesteps >= self.next_report:
            self.next_report = self.next_report + self.every
            self._report()
        return True                  # False would stop the training early.

    def _on_rollout_end(self):
        """Record this round's numbers. Stable-Baselines3 writes them out with its own
        (reward, episode length, losses) once the networks have learned from the round."""
        if not self.outcomes:
            return
        counts = Counter(self.outcomes)
        for outcome in OUTCOMES:
            self.logger.record(f"outcomes/{outcome}", counts[outcome] / len(self.outcomes))
        for term in sorted(set().union(*self.terms)):
            average = sum(episode[term] for episode in self.terms) / len(self.terms)
            self.logger.record(f"reward_terms/{term}", average)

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


class Checkpoints(BaseCallback):
    """Every `every` steps: save the network, and test it fairly with our own evaluate().

    The training numbers are noisy: they come from whatever starts happened to come up, and
    the pilot still explores with random variation. A checkpoint test flies the pilot's best
    guess on the same seeded starts every time, so the results can be compared directly.
    """

    def __init__(self, every, folder, stage, episodes, show=True, report=None):
        super().__init__()
        self.every, self.folder, self.stage, self.episodes = every, folder, stage, episodes
        self.show = show
        self.report = report     # A function to tell each test to, or None.
        self.next_check = every
        self.results = []            # One {"steps", "landed", "crashed", "reward"} per test.

    def _on_training_start(self):
        self.next_check = self.num_timesteps + self.every
        if self.num_timesteps > 0:
            # Continuing a saved pilot: first test it as it is, on the new stage. That's the
            # starting point the rest of the training is measured against.
            self.check()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # At the START of a round, the networks have learned from every step so far, so the
        # step count and the network match. (At the end of a round they don't yet: the
        # networks only learn from a round after it's flown.)
        if self.num_timesteps >= self.next_check:
            self.next_check = self.next_check + self.every
            self.check()

    def check(self):
        """Save the network as it is now, then test it. Also called once after training."""
        steps = int(self.num_timesteps)
        (self.folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.model.save(self.folder / "checkpoints" / CHECKPOINT_NAME.format(steps))
        report = evaluate(NetworkPilot(self.model), self.stage, self.episodes, EVALUATION_SEED)
        result = {"steps": steps, "landed": report.rate("landed"),
                  "crashed": report.rate("crashed"),
                  "reward": round(report.mean(r.reward for r in report.results), 1)}
        self.results.append(result)
        if self.report:
            self.report({"kind": "test", **result})
        self.logger.record("evaluation/landed", result["landed"])
        self.logger.record("evaluation/crashed", result["crashed"])
        self.logger.record("evaluation/reward", result["reward"])
        if self.show:
            print(f"{'':>9}  checkpoint test, {self.episodes} fixed starts:   "
                  f"reward {result['reward']:+7.1f}   landed {result['landed']:4.0%}   "
                  f"crashed {result['crashed']:4.0%}")

    def best(self):
        """The best test: most landings, and the highest reward among equals."""
        return max(self.results, key=lambda result: (result["landed"], result["reward"]))


class Reporter(BaseCallback):
    """Tells someone else how training is going, and stops it when they ask.

    report: a function that takes one message, a plain dictionary (so it can be sent to
    another process). Messages, in order:
        {"kind": "started", "steps": ..., "goal": ...}            once, at the start
        {"kind": "progress", "steps": ..., "seconds": ...,
         "episodes": [(outcome, total reward), ...]}               after each round
        {"kind": "test", "steps": ..., "landed": ..., ...}        after each checkpoint test
        {"kind": "saved", "name": ..., "steps": ..., ...}         once, at the very end
    (train() sends the last one.) The episodes are the ones that ended during that round.

    stop: anything with an is_set() method, like a threading.Event or a
    multiprocessing.Event. Once it's set, training stops at the next step, and train()
    still tests and saves the network as it is then.
    """

    def __init__(self, report, stop, goal):
        super().__init__()
        self.report = report or (lambda message: None)
        self.stop = stop
        self.goal = goal         # The step count training is aiming for.
        self.finished = []       # Episodes that ended since the last progress message.
        self.stopped = False
        self.start = time.perf_counter()

    def _on_training_start(self):
        self.report({"kind": "started", "steps": int(self.num_timesteps), "goal": self.goal})

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.finished.append((info["outcome"], round(float(info["episode"]["r"]), 1)))
        if self.stop is not None and self.stop.is_set():
            self.stopped = True
            return False         # Stable-Baselines3 stops learning when a callback says so.
        return True

    def _on_rollout_end(self):
        self.report({"kind": "progress", "steps": int(self.num_timesteps),
                     "seconds": round(time.perf_counter() - self.start, 1),
                     "episodes": self.finished})
        self.finished = []


def train(name, stage, steps, seed=0, envs=8, folder=PILOTS_FOLDER, overwrite=False, quiet=False,
          charts=None, checkpoint_every=50_000, test_episodes=50, keep="last", processes=False,
          ppo=None, start_from=None, report=None, stop=None):
    """Train a new pilot and save it. Returns the folder it was saved in.

    processes: fly each rocket in its own process, so several CPU cores share the flying.
    ppo: PPO settings that differ from Stable-Baselines3's defaults, like {"batch_size": 256}.
    start_from: the name of a saved pilot to start from, instead of a new network. Its
    network keeps learning on `stage`; the saved pilot itself is left as it was. Training in
    lessons like this, easy stage first, is called a curriculum.

    charts: a folder for TensorBoard charts (like "runs"), or None for no charts.
    checkpoint_every: save and test the network this often, in steps.
    keep: "last" keeps the network as it is at the end; "best" keeps the checkpoint that
    tested best (training can get worse again near the end).
    report, stop: for following and stopping training from elsewhere, like the Training
    Lab. See Reporter. A stopped pilot is saved all the same, as it was when it stopped.
    """
    check_name(name)
    parent = None
    if start_from is not None:
        if start_from == name:
            # --overwrite would delete the very pilot we want to start from.
            raise ValueError("The new pilot needs its own name, not the one it starts from")
        parent = load_manifest(start_from, folder)   # Fails now if there's no such pilot.
        if parent["feature_names"] != list(DEFAULT_FEATURES):
            raise ValueError(f"{start_from!r} sees different features than the environment "
                             "gives now, so its network can't continue")
    target = pilot_folder(name, folder)
    if target.exists():
        if not overwrite:
            # Check before training, not after: no one wants to lose an hour to a name clash.
            raise FileExistsError(f"A pilot called {name!r} already exists (use --overwrite)")
        shutil.rmtree(target)        # Asked for: start clean, without the old checkpoints.
    if keep not in ("last", "best"):
        raise ValueError(f"keep must be 'last' or 'best', not {keep!r}")
    torch.set_num_threads(1)         # Small networks: one thread is fastest.

    # Several rockets fly at once, each with its own seed; PPO learns from all of them. In
    # one process they take turns; in separate processes they really fly at the same time.
    ppo = dict(ppo or {})
    env = make_vec_env(lambda: RocketLanderEnv(stage), n_envs=envs, seed=seed,
                       vec_env_cls=SubprocVecEnv if processes else DummyVecEnv)
    charts = None if charts is None else str(charts)
    if parent is None:
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                    tensorboard_log=charts, **ppo)
    else:
        # The saved network, with its settings and step count, now flying the new rockets.
        # Settings given in `ppo` replace the saved ones.
        model = PPO.load(pilot_folder(start_from, folder) / "model.zip", env=env, device="cpu",
                         seed=seed, tensorboard_log=charts, **ppo)
        ppo = {**parent.get("ppo", {}), **ppo}     # Older pilots didn't record it.
    started = time.perf_counter()
    checkpoints = Checkpoints(checkpoint_every, target, stage, test_episodes, show=not quiet,
                              report=report)
    goal = steps + (0 if parent is None else model.num_timesteps)
    reporter = Reporter(report, stop, goal)
    # tb_log_name: this run's name in TensorBoard (a number is added if it's used already).
    # reset_num_timesteps=False: a continued pilot keeps counting from its saved steps, so
    # its learning curve carries on where the earlier lesson ended.
    # Callbacks run in this order. The reporter goes first, so "started" is always the first
    # message: a continued pilot's starting test comes right after it, not before.
    model.learn(steps, callback=[reporter, Progress(steps, envs, show=not quiet), checkpoints],
                tb_log_name=name, reset_num_timesteps=parent is None)
    seconds = time.perf_counter() - started
    env.close()                      # Ends the rockets' processes, if there are any.
    if not checkpoints.results or checkpoints.results[-1]["steps"] != model.num_timesteps:
        checkpoints.check()          # Always test the final network too...
        model.logger.dump(int(model.num_timesteps))    # ...and write its charts out.
    best = checkpoints.best()
    kept_steps = best["steps"] if keep == "best" else checkpoints.results[-1]["steps"]
    if keep == "best":
        model = PPO.load(target / "checkpoints" / CHECKPOINT_NAME.format(best["steps"]),
                         device="cpu")

    manifest = {
        "name": name,
        "algorithm": "PPO",
        "environment": "RocketLander-v0",
        "feature_names": list(DEFAULT_FEATURES),
        "stage": stage.to_dict(),
        "rewards": dataclasses.asdict(Rewards()),
        # PPO learns in whole rounds (2,048 decisions x the number of rockets), so it can
        # do a little more than asked: record what it really did.
        "steps": int(checkpoints.results[-1]["steps"]),
        "seed": seed,
        "parallel_rockets": envs,
        "processes": processes,
        "ppo": ppo,                          # Only the settings changed from the defaults.
        "training_seconds": round(seconds, 1),
        "created": datetime.now().isoformat(timespec="seconds"),
        "tests": checkpoints.results,        # Every checkpoint test, in order.
        "kept": kept_steps,
        "start_from": start_from,
        "stopped_early": reporter.stopped,   # Stopped before reaching its goal.
        # Every stage this network has trained on, in order, and the step count each lesson
        # ended at. A pilot trained from scratch has a single lesson.
        "lessons": lessons(parent) + [{"stage": stage.name, "steps": int(kept_steps)}],
    }
    # The folder already exists (it holds the checkpoints), and was checked at the start.
    saved = save_pilot(model, manifest, folder, overwrite=True)
    if report:
        report({"kind": "saved", "name": name, "steps": manifest["steps"],
                "kept": manifest["kept"], "stopped_early": reporter.stopped,
                "seconds": manifest["training_seconds"]})
    return saved


# Command-line defaults, chosen by the step 23 experiments (experiments.py): batch 256 learned
# as well as 64 on two seeds, 1.6x faster; 12 rockets in their own processes add more speed.
# train() itself keeps the plain defaults (8 rockets, one process, PPO's batch of 64).
DEFAULT_ENVS = 12
DEFAULT_BATCH_SIZE = 256
PPO_BATCH_SIZE = 64          # Stable-Baselines3's own default: no need to record it.


def parse_arguments(argv=None):
    """Read the command line (or `argv`, a list of words, in tests)."""
    parser = argparse.ArgumentParser(description="Train a pilot with PPO.")
    parser.add_argument("--name", required=True, help="the new pilot's name, like RL-01")
    parser.add_argument("--stage", type=stage_argument, default="Gentle",
                        help="where training episodes start: a built-in stage, or one you "
                             "saved (Gentle)")
    parser.add_argument("--steps", type=int, default=500_000,
                        help="how many decisions to learn from (500000); with --start-from, "
                             "this many more")
    parser.add_argument("--start-from", metavar="PILOT",
                        help="continue training this saved pilot's network on --stage")
    parser.add_argument("--seed", type=int, default=0, help="the same seed trains the same pilot (0)")
    parser.add_argument("--envs", type=int, default=DEFAULT_ENVS,
                        help=f"rockets flying at once ({DEFAULT_ENVS})")
    # BooleanOptionalAction makes two switches: --processes (the default) and --no-processes.
    parser.add_argument("--processes", action=argparse.BooleanOptionalAction, default=True,
                        help="fly each rocket in its own process, using more CPU cores (on)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"decisions per network update; bigger is faster ({DEFAULT_BATCH_SIZE})")
    parser.add_argument("--overwrite", action="store_true", help="replace a pilot with this name")
    parser.add_argument("--checkpoint-every", type=int, default=50_000,
                        help="save and test the network this often, in steps (50000)")
    parser.add_argument("--test-episodes", type=int, default=50,
                        help="fixed starts each checkpoint is tested on (50)")
    parser.add_argument("--keep", choices=["last", "best"], default="last",
                        help="keep the final network, or the best-tested checkpoint (last)")
    parser.add_argument("--no-charts", action="store_true",
                        help=f"don't record TensorBoard charts in {RUNS_FOLDER}/")
    return parser.parse_args(argv)


def ppo_settings(args):
    """The PPO settings that differ from Stable-Baselines3's defaults."""
    return {} if args.batch_size == PPO_BATCH_SIZE else {"batch_size": args.batch_size}


def main():
    args = parse_arguments()
    where = "in separate processes" if args.processes else "in one process"
    origin = f", starting from {args.start_from!r}" if args.start_from else ""
    print(f"Training {args.name!r} on stage {args.stage.name!r}{origin}: {args.steps:,} steps, "
          f"{args.envs} rockets at once {where}, batch {args.batch_size}, seed {args.seed}\n")
    try:
        folder = train(args.name, args.stage, args.steps, args.seed, args.envs,
                       overwrite=args.overwrite, charts=None if args.no_charts else RUNS_FOLDER,
                       checkpoint_every=args.checkpoint_every, test_episodes=args.test_episodes,
                       keep=args.keep, processes=args.processes,
                       ppo=ppo_settings(args), start_from=args.start_from)
    except (FileExistsError, FileNotFoundError, ValueError) as problem:
        # SystemExit with a text prints just that text and stops: no long traceback.
        raise SystemExit(f"Can't train: {problem}")
    except ImportError:
        raise SystemExit("Can't record charts: TensorBoard isn't installed. Install it "
                         "(see requirements.txt), or train with --no-charts.")
    print(f"\nSaved in {folder}")
    manifest = load_manifest(args.name)
    best = max(manifest["tests"], key=lambda test: (test["landed"], test["reward"]))
    print(f"Kept the network from {manifest['kept']:,} steps. Best test: {best['landed']:.0%} "
          f"landed at {best['steps']:,} steps.")


if __name__ == "__main__":
    main()
