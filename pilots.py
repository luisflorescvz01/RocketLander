"""Pilots: anything that looks at an observation and decides an action.

Every pilot (random, hand-written, or a trained neural network later) has the same two
methods, so the evaluation, the game and the Training Lab can use any of them the same way.
No pygame here.
"""

import numpy as np

from rocket_env import DEFAULT_FEATURES


class Pilot:
    """The shape every pilot has. Real pilots are subclasses that fill in act().

    name: shown in results. feature_names: what this pilot needs to see, in order; the
    environment builds its observations from these names.
    """
    name = "pilot"
    feature_names = DEFAULT_FEATURES

    def reset(self):
        """Called at the start of every episode. Pilots that remember things clear them here."""

    def act(self, observation):
        """observation (scaled numbers, in feature_names order) -> action [throttle, nozzle],
        each from -1 to 1."""
        raise NotImplementedError("Each pilot decides in its own way.")


class RandomPilot(Pilot):
    """Presses random buttons. Every other pilot has to do better than this one."""
    name = "random"

    def __init__(self, seed=0):
        # Its own seeded generator: the same seed presses exactly the same buttons.
        self.random = np.random.default_rng(seed)

    def act(self, observation):
        return self.random.uniform(-1.0, 1.0, size=2).astype(np.float32)


class EngineOffPilot(Pilot):
    """Never fires the engine: a free fall every time. Useful in tests."""
    name = "engine off"

    def act(self, observation):
        return np.array([-1.0, 0.0], dtype=np.float32)       # Throttle -1 = off.
