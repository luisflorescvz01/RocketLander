"""Rewards: the numbers that tell a learning pilot what we want.

The pilot never sees these rules. It only gets one number after each decision, and slowly
learns which behavior makes the total over an episode as big as possible. So the numbers
must rank what we want correctly, or the pilot will happily learn the wrong thing.

The reward is a sum of named terms, so it can be explained ("+120: landed, +15: gentle")
and new terms can be added later without touching the environment. No pygame here.
"""

import math
from dataclasses import dataclass

from sim.physics import PAD_WIDTH, SAFE_SPEED


@dataclass(frozen=True)
class Rewards:
    """What each ending is worth. Change these numbers to change what the pilot wants.

    The order is what matters: landed > landed off pad > still flying at the time limit >
    crashed = flew away. Flying away costs as much as crashing: if it cost less, a pilot
    that can't land yet would learn to flee instead of trying.
    """
    landed: float = 100.0            # Settled on both legs on the pad.
    landed_center: float = 20.0      # Up to this much more for landing at the pad's center...
    landed_gently: float = 20.0      # ...and up to this much more for a soft touchdown.
    off_pad: float = 20.0            # Settled safely, but next to the pad.
    crashed: float = -100.0
    out_of_bounds: float = -100.0
    # A timeout ends the episode early ("truncated") rather than really ending it, so it
    # gets no reward of its own: the learner knows the flight could have gone on.

    # Shaping: small rewards along the way, for getting closer to a good landing. They come
    # from a "potential" (see potential() below): how far the rocket is from where we want
    # it. These weights say how bad each kind of "far" is.
    shaping_distance: float = 1.0    # Per meter from the pad's center (sideways and up).
    shaping_speed: float = 2.0       # Per m/s of speed.
    shaping_tilt: float = 20.0       # Per radian of tilt (about 0.35 per degree).
    # A small cost for every kg of fuel burned: of two good landings, prefer the thriftier.
    fuel: float = 0.3


def potential(rewards, rocket):
    """How close the rocket is to a good landing: 0 is perfect, more negative is further away.

    It counts the distance to the pad's center, the speed, and the tilt. The shaping reward
    for each decision is the CHANGE in this potential: positive when the rocket got closer
    to a good landing, negative when it got further away.

    Why a change in a potential, and not just "+1 for moving closer"? Because the changes add
    up to (potential at the end) - (potential at the start), whatever happens in between. So
    shaping can never be farmed: flying away and coming back, or circling the pad, earns
    exactly nothing. It guides the pilot without changing what the best landing is.
    """
    distance = math.hypot(rocket.pad_offset(), max(0.0, rocket.clearance()))
    speed = math.hypot(rocket.vx, rocket.vy)
    tilt = abs(rocket.tilt())
    return -(rewards.shaping_distance * distance + rewards.shaping_speed * speed
             + rewards.shaping_tilt * tilt)


def step_terms(rewards, potential_before, potential_after, fuel_burned):
    """The reward terms every decision gets, as {name: value}."""
    return {"shaping": potential_after - potential_before,
            "fuel": -rewards.fuel * fuel_burned}


def outcome_terms(rewards, rocket, outcome):
    """The reward terms for how the episode ended, as {name: value}. Empty while flying."""
    if outcome == "landed":
        # 1 at the pad's center, 0 at its edge.
        centered = max(0.0, 1.0 - abs(rocket.pad_offset()) / (PAD_WIDTH / 2))
        # 1 for touching down at 0 m/s, 0 at the fastest speed a leg survives.
        gentle = max(0.0, 1.0 - rocket.impact_speed / SAFE_SPEED)
        return {"landed": rewards.landed,
                "landed_center": rewards.landed_center * centered,
                "landed_gently": rewards.landed_gently * gentle}
    if outcome in ("off_pad", "crashed", "out_of_bounds"):
        return {outcome: getattr(rewards, outcome)}
    return {}                        # Still flying, or out of time.
