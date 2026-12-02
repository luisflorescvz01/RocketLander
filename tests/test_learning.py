"""Automated checks that a learning library can work with our environment.

These don't check that learning works well (that takes minutes, not a test's seconds);
they check that everything fits together, so a long training run can't fail on a detail.
"""

import warnings

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from ai.rocket_env import RocketLanderEnv
from sim.stages import BUILTIN_STAGES

torch.set_num_threads(1)         # Small networks: one thread is fastest.


def test_stable_baselines3s_own_checker_accepts_the_environment():
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # Any warning fails the test.
        check_env(RocketLanderEnv(BUILTIN_STAGES["Gentle"]))


def test_ppo_can_train_and_then_fly_inside_the_action_space():
    env = RocketLanderEnv(BUILTIN_STAGES["Gentle"])
    model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, seed=0, device="cpu")
    model.learn(256)                             # Two tiny rounds of learning.
    observation, info = env.reset(seed=0)
    for _ in range(20):
        action, _ = model.predict(observation, deterministic=True)
        assert env.action_space.contains(action)
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            observation, info = env.reset()


def test_the_same_seed_trains_the_same_network():
    def trained_weights():
        env = RocketLanderEnv(BUILTIN_STAGES["Gentle"])
        model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, seed=3, device="cpu")
        model.learn(256)
        return [p.detach().numpy().copy() for p in model.policy.parameters()]

    first, second = trained_weights(), trained_weights()
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
