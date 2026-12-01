"""A Gymnasium environment around physics.py, so an AI pilot can fly the rocket.

The AI sees the rocket as a short list of numbers (the observation), answers with two
numbers (the action: throttle and nozzle), and gets a reward. No pygame here.
"""

from dataclasses import dataclass
from typing import Callable

import gymnasium as gym
import numpy as np

from physics import GRAVITY, MAX_GIMBAL, START_FUEL, Rocket, StartSettings
from stages import BUILTIN_STAGES, FixedStart


# --- What the pilot sees ------------------------------------------------------------------

@dataclass(frozen=True)
class Feature:
    """One number in the observation: how to read it from a rocket, and its typical size.

    Neural networks learn best when every input is roughly between -1 and 1, so each value
    is divided by `scale`: a typical size for it. A height of 40 m becomes 0.8, a sideways
    speed of 3 m/s becomes 0.3. Values can go past 1 (a 100 m start is 2.0); that's fine.
    """
    read: Callable[[Rocket], float]
    scale: float
    description: str


# Every feature a pilot could see, by name. A pilot remembers the names it was trained with,
# so new features (wind, drag) can be added here later without breaking older pilots.
FEATURES = {
    "pad_offset": Feature(lambda r: r.pad_offset(), 20.0, "stance center to pad center, m"),
    "height": Feature(lambda r: r.clearance(), 50.0, "lowest point above the ground, m"),
    "vx": Feature(lambda r: r.vx, 10.0, "sideways speed, m/s"),
    "vy": Feature(lambda r: r.vy, 10.0, "vertical speed, m/s"),
    # The tilt as sine and cosine: +179° and -179° are almost the same direction, and
    # sin/cos say so, while the raw angle would jump from +1 to -1 between them.
    "tilt_sin": Feature(lambda r: np.sin(r.angle), 1.0, "sine of the tilt"),
    "tilt_cos": Feature(lambda r: np.cos(r.angle), 1.0, "cosine of the tilt"),
    "spin": Feature(lambda r: r.spin, 1.0, "turning speed, rad/s"),
    "gimbal": Feature(lambda r: r.gimbal, MAX_GIMBAL, "nozzle angle, -1 to 1"),
    "fuel": Feature(lambda r: r.fuel, START_FUEL, "fuel left, 0 to 1 of a full tank"),
    "legs": Feature(lambda r: r.leg_deploy, 1.0, "legs: 0 stowed, 1 open"),
    "left_foot": Feature(lambda r: float(r.foot_contacts[0]), 1.0, "left foot down: 0 or 1"),
    "right_foot": Feature(lambda r: float(r.foot_contacts[1]), 1.0, "right foot down: 0 or 1"),
    "gravity": Feature(lambda r: r.gravity, GRAVITY, "gravity, 1 = Earth"),
}
DEFAULT_FEATURES = tuple(FEATURES)       # A new pilot sees all of them, in this order.

OBSERVATION_LIMIT = 10.0     # Scaled values are clipped to +-this, so they always fit the space.

# --- How an episode runs --------------------------------------------------------------------
DECISION_FRAMES = 3          # Each action is held for this many physics frames: 20 decisions/s.
TIME_LIMIT = 30.0            # Simulated seconds before an episode is cut off (truncated).
MAX_DISTANCE = 80.0          # Flying further than this from the pad, sideways, is out of bounds...
MAX_HEIGHT = 150.0           # ...and so is climbing higher than this, m.


def observe(rocket, feature_names=DEFAULT_FEATURES):
    """The rocket as the pilot sees it: one scaled number per feature, in order."""
    values = [FEATURES[name].read(rocket) / FEATURES[name].scale for name in feature_names]
    # float32: the number type neural network libraries use. np.clip keeps every value
    # inside the observation space, even in a wild crash.
    return np.clip(np.array(values, dtype=np.float32), -OBSERVATION_LIMIT, OBSERVATION_LIMIT)


# --- What the pilot does ------------------------------------------------------------------

def to_controls(action):
    """The pilot's action (two numbers from -1 to 1) -> (throttle 0..1, gimbal_command -1..1).

    Learning libraries work best when every action number has the same -1..1 range, so the
    throttle is squeezed into it too: -1 = engine off, 0 = half, +1 = full.
    """
    throttle = (float(action[0]) + 1) / 2
    gimbal_command = float(action[1])
    return min(1.0, max(0.0, throttle)), min(1.0, max(-1.0, gimbal_command))


# --- The environment ----------------------------------------------------------------------

class RocketLanderEnv(gym.Env):
    """One landing attempt per episode.

    reset() starts an episode from the stage; step(action) flies DECISION_FRAMES physics
    frames with that action. An episode ends when the outcome is decided (landed, off pad,
    crashed, out of bounds: "terminated") or when time runs out ("truncated").

    stage: where episodes start. A Stage (fixed values and random ranges), a StartSettings
    (always exactly that start, even outside the menu's limits), or None for the classic start.
    """

    def __init__(self, stage=None, feature_names=DEFAULT_FEATURES):
        super().__init__()
        if stage is None:
            stage = BUILTIN_STAGES["Classic"]
        elif isinstance(stage, StartSettings):
            stage = FixedStart(stage)
        self.stage = stage
        self.feature_names = tuple(feature_names)
        unknown = [name for name in self.feature_names if name not in FEATURES]
        if unknown:
            raise ValueError(f"Unknown observation features: {unknown}")

        # The spaces tell a learning library what to expect. A Box is a list of numbers,
        # each between a low and a high value.
        self.observation_space = gym.spaces.Box(
            -OBSERVATION_LIMIT, OBSERVATION_LIMIT, shape=(len(self.feature_names),),
            dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.rocket = Rocket()                    # A real start comes with reset().

    def reset(self, seed=None, options=None):
        """Start a new episode. Returns (observation, info).

        seed: Gymnasium's reset() uses it to create self.np_random, the environment's own
        random number generator. The stage draws each start from it, so the same seed always
        gives the same series of starts. Without a seed, the generator just keeps going.
        options={"settings": StartSettings(...)} overrides the start for this one episode.
        """
        super().reset(seed=seed)
        if options and "settings" in options:
            settings = options["settings"]
        else:
            settings = self.stage.sample(self.np_random)
        self.rocket = Rocket(settings)
        return observe(self.rocket, self.feature_names), self._info(None)

    def step(self, action):
        """Fly one decision. Returns (observation, reward, terminated, truncated, info)."""
        throttle, gimbal_command = to_controls(action)
        for _ in range(DECISION_FRAMES):
            self.rocket.step(throttle, gimbal_command)
            if self.rocket.status != "flying":
                break                    # The outcome is decided: no need to keep flying.

        outcome = self._outcome()
        # terminated: the episode reached a real ending; what happens next no longer matters.
        # truncated: we just stopped watching; the flight itself could have gone on.
        terminated = outcome in ("landed", "off_pad", "crashed", "out_of_bounds")
        truncated = outcome == "timeout"
        reward = 0.0                     # A placeholder: the rewards are designed in step 20.
        return (observe(self.rocket, self.feature_names), reward, terminated, truncated,
                self._info(outcome))

    def _outcome(self):
        """How the episode ended, or None while it's still going."""
        rocket = self.rocket
        if rocket.status != "flying":
            return rocket.status         # "landed", "off_pad" or "crashed".
        if abs(rocket.pad_offset()) > MAX_DISTANCE or rocket.clearance() > MAX_HEIGHT:
            return "out_of_bounds"
        if rocket.time >= TIME_LIMIT:
            return "timeout"
        return None

    def _info(self, outcome):
        """Extra facts for us, not for the pilot: learning libraries ignore info."""
        return {"outcome": outcome, "time": self.rocket.time, "fuel": self.rocket.fuel}
