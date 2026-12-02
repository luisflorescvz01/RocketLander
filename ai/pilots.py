"""Pilots: anything that looks at an observation and decides an action.

Every pilot (random, hand-written, or a trained neural network later) has the same two
methods, so the evaluation, the game and the Training Lab can use any of them the same way.
No pygame here.
"""

import math

import numpy as np

from sim.physics import DRY_MASS, MAX_GIMBAL, MAX_THRUST, NOZZLE_ARM, ROCKET_HEIGHT, ROCKET_WIDTH
from ai.pilot_store import PILOTS_FOLDER, load_manifest, pilot_folder
from ai.rocket_env import DEFAULT_FEATURES, FEATURES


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


class NetworkPilot(Pilot):
    """A pilot flown by a trained network (a Stable-Baselines3 model) already in memory.

    During training it lets us evaluate the network as it is right now; TrainedPilot
    below loads one from a saved pilot.
    """

    def __init__(self, model, feature_names=DEFAULT_FEATURES, name="network"):
        self.model = model
        self.feature_names = tuple(feature_names)
        self.name = name

    def act(self, observation):
        # deterministic=True: the network's best guess, without the random variation it
        # used while training to try new things.
        action, _ = self.model.predict(observation, deterministic=True)
        return action


class TrainedPilot(NetworkPilot):
    """A pilot trained with train.py, loaded from pilots/<name>/.

    It sees exactly the features listed in its manifest, in that order, even if newer
    features have been added to the environment since it was trained.
    """

    def __init__(self, name, folder=PILOTS_FOLDER):
        # Imported here, not at the top: loading PyTorch takes a few seconds, and pilots that
        # don't need it (random, autopilot) shouldn't have to wait for it.
        from stable_baselines3 import PPO

        self.manifest = load_manifest(name, folder)
        model = PPO.load(pilot_folder(name, folder) / "model.zip", device="cpu")
        super().__init__(model, self.manifest["feature_names"], name)


class Autopilot(Pilot):
    """A hand-written pilot that lands, seeing only what an AI pilot would see.

    It proves the task can be solved, and sets the score a trained pilot should beat. Three
    controllers work together, each one simple:
      - Down: a descent speed that shrinks with height, held with the throttle.
      - Sideways: aim for the pad; lean the rocket to speed up or slow down sideways.
      - Turning: swing the nozzle to reach that lean, without overshooting.
    Near the ground, a final gate waits until the rocket is calm before touching down.
    """
    name = "autopilot"

    # Down.
    BRAKE = 1.5                  # Descent speed = sqrt(2 x BRAKE x height): slower when lower.
    MIN_DESCENT = 1.0            # The slowest it comes down (the touchdown speed), m/s.
    MAX_DESCENT = 12.0           # The fastest it comes down, m/s.
    SPEED_GAIN = 2.0             # How firmly the throttle corrects the vertical speed, 1/s.
    # Sideways.
    APPROACH_GAIN = 0.25         # Sideways speed toward the pad, per m away from it, 1/s.
    MAX_SIDE_SPEED = 4.0         # m/s.
    SIDE_GAIN = 1.0              # How firmly the lean corrects the sideways speed, 1/s.
    MAX_LEAN = math.radians(12)
    # Turning.
    TURN_RATE = 2.5              # How quickly it turns to the wanted lean (at most), 1/s.
    # The final approach.
    GATE_HEIGHT = 6.0            # Below this height, only descend when...
    GATE_OFFSET = 3.0            # ...within this distance of the pad center, m...
    GATE_SPEED = 0.5             # ...drifting sideways slower than this, m/s...
    GATE_TILT = math.radians(4)  # ...and tilted less than this.
    UPRIGHT_HEIGHT = 1.0         # Below this height, stand straight up for touchdown, m.

    def act(self, observation):
        # Undo the scaling: back to meters, seconds and radians.
        seen = {name: value * FEATURES[name].scale
                for name, value in zip(self.feature_names, observation)}
        if seen["left_foot"] > 0.5 or seen["right_foot"] > 0.5:
            return np.array([-1.0, 0.0], dtype=np.float32)    # Touched down: engine off.
        height, offset, vx, vy = seen["height"], seen["pad_offset"], seen["vx"], seen["vy"]
        tilt = math.atan2(seen["tilt_sin"], seen["tilt_cos"])
        gravity, spin = seen["gravity"], seen["spin"]
        mass = DRY_MASS + seen["fuel"]

        # --- Down -----------------------------------------------------------------------
        # Like a braking curve: the lower, the slower. sqrt(2 x a x h) is the speed from
        # which a steady deceleration a stops exactly at the ground.
        want_vy = -min(self.MAX_DESCENT,
                       max(self.MIN_DESCENT, math.sqrt(2 * self.BRAKE * max(height, 0.0))))
        calm = abs(vx) < self.GATE_SPEED and abs(tilt) < self.GATE_TILT
        if height < self.GATE_HEIGHT and (abs(offset) > self.GATE_OFFSET or not calm):
            want_vy = 0.0                # The final gate: hover until over the pad and calm.
        # (No need to wait for the legs: they open in 1.5 s from 20 m up, and this braking
        # curve always takes longer than that to come down.)
        # F = m a: enough thrust to cancel gravity, plus a push toward the wanted speed.
        # A tilted engine pushes up less (cos), so it needs a little more.
        upward = gravity + self.SPEED_GAIN * (want_vy - vy)
        throttle = mass * upward / (MAX_THRUST * max(0.5, math.cos(tilt)))
        throttle = min(1.0, max(0.0, throttle))

        # --- How quickly can it turn right now? ------------------------------------------
        # The nozzle's strongest twist is thrust x sin(max gimbal) x arm; divided by the
        # inertia, that's the strongest angular acceleration. Low thrust (like hovering on
        # Mars) means weak turning, so everything sideways has to be gentler.
        inertia = mass * (ROCKET_HEIGHT ** 2 + ROCKET_WIDTH ** 2) / 12
        thrust = max(throttle * MAX_THRUST, 1e-6)
        strongest = thrust * math.sin(MAX_GIMBAL) * NOZZLE_ARM / inertia
        # Ask for at most half of it for a full lean, so the nozzle never runs out of range.
        turn_rate = min(self.TURN_RATE, math.sqrt(0.5 * strongest / self.MAX_LEAN))
        gentler = turn_rate / self.TURN_RATE  # 1 with plenty of thrust, smaller with little.

        # --- Sideways -------------------------------------------------------------------
        # Head for the pad, more slowly when close. Then lean to reach that speed: leaning
        # by an angle gives a sideways acceleration of gravity x tan(angle).
        approach = self.APPROACH_GAIN * gentler
        want_vx = max(-self.MAX_SIDE_SPEED, min(self.MAX_SIDE_SPEED, -approach * offset))
        lean = math.atan(self.SIDE_GAIN * gentler * (want_vx - vx) / gravity)
        lean = max(-self.MAX_LEAN, min(self.MAX_LEAN, lean))
        if height < self.UPRIGHT_HEIGHT:
            lean = 0.0

        # --- Turning --------------------------------------------------------------------
        # The angular acceleration that reaches the lean without overshooting ("critically
        # damped"), then the nozzle angle that gives exactly that at the current thrust.
        want_alpha = turn_rate ** 2 * (lean - tilt) - 2 * turn_rate * spin
        sine = inertia * want_alpha / (thrust * NOZZLE_ARM)
        gimbal = math.asin(min(1.0, max(-1.0, sine))) / MAX_GIMBAL
        return np.array([2 * throttle - 1, min(1.0, max(-1.0, gimbal))], dtype=np.float32)
