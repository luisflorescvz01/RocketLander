"""Rewards: the numbers that tell a learning pilot what we want.

The pilot never sees these rules. It only gets one number after each decision, and slowly
learns which behavior makes the total over an episode as big as possible. So the numbers
must rank what we want correctly, or the pilot will happily learn the wrong thing.

The reward is a sum of named terms, so it can be explained ("+120: landed, +15: gentle")
and new terms can be added later without touching the environment. No pygame here.
"""

from dataclasses import dataclass

from physics import PAD_WIDTH, SAFE_SPEED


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
