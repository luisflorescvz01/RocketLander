"""Every start setting, defined once: its limits, step, unit and how it's shown.

The menu, the stages and the AI environment all read this list, so a new setting (like
wind) is added here once and shows up everywhere. No pygame here.
"""

from dataclasses import dataclass


def signed(value, unit):
    """A number with its sign, one decimal and a unit: +1.2 m/s. Rounding first means a tiny
    negative number shows as +0.0, not -0.0."""
    return f"{round(value, 1) + 0.0:+.1f}{unit}"


@dataclass(frozen=True)
class Field:
    """One start setting: which one, how it's shown, and its limits."""
    name: str            # The StartSettings attribute it is, like "height".
    label: str           # What the menu calls it.
    low: float           # Smallest allowed value.
    high: float          # Largest allowed value.
    step: float          # How much one press in the menu changes it.
    unit: str
    decimals: int = 0    # Decimals shown, for values without a sign.
    has_sign: bool = False   # Show "+" or "-": for directions, like left / right.

    def show(self, value):
        """The value as the menu shows it, with its unit."""
        if self.has_sign:
            return signed(value, self.unit)
        return f"{value:.{self.decimals}f}{self.unit}"


FIELDS = [
    Field("height", "Altitude", 10, 100, 5, " m"),
    Field("x", "From pad", -40, 40, 1, " m", has_sign=True),
    Field("vy", "Vertical", -20, 10, 1, " m/s", has_sign=True),
    Field("vx", "Sideways", -10, 10, 0.5, " m/s", has_sign=True),
    Field("angle", "Tilt", -30, 30, 1, "°", has_sign=True),
    Field("fuel", "Fuel", 5, 30, 1, " kg"),
    Field("gravity", "Gravity", 1.0, 15.0, 0.25, " m/s²", decimals=2),
]
FIELDS_BY_NAME = {field.name: field for field in FIELDS}
GRAVITY_PRESETS = [("Moon", 1.62), ("Mars", 3.71), ("Earth", 9.81)]
