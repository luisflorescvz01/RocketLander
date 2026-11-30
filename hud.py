"""The on-screen information: the flight readout and the result message. Only reads the rocket."""

import math

from physics import GRAVITY, DRY_MASS, MAX_THRUST, PAD_WIDTH

TEXT_COLOR = (30, 40, 45)
LANDED_COLOR = (20, 120, 80)
OFF_PAD_COLOR = (170, 110, 20)
CRASHED_COLOR = (180, 50, 40)


def draw_readout(screen, font, rocket):
    """The numbers in the top-left corner, one per line, so we can check the physics."""
    weight = (DRY_MASS + rocket.fuel) * GRAVITY
    clearance = max(0.0, rocket.clearance())
    lines = [f"time      {rocket.time:5.2f} s",
             f"height    {clearance:5.1f} m",
             f"speed     {rocket.vy:+6.1f} m/s",
             f"to pad    {rocket.pad_offset():+6.1f} m",
             f"side spd  {rocket.vx:+6.1f} m/s",
             f"tilt      {math.degrees(rocket.tilt()):+6.1f} °",
             f"spin      {math.degrees(rocket.spin):+6.1f} °/s",
             f"nozzle    {math.degrees(rocket.gimbal):+6.1f} °   (A / D)",
             f"throttle  {rocket.throttle:5.0%}   (W / S)",
             f"fuel      {rocket.fuel:5.1f} kg",
             f"max TWR   {MAX_THRUST / weight:5.2f}"]
    if rocket.leg_deploy == 0:
        lines.append("legs      stowed")
    elif rocket.leg_deploy < 1:
        lines.append(f"legs      opening {rocket.leg_deploy:.0%}")
    else:
        lines.append("legs      open")
    left, right = ("broken" if broken else "down" if touching else "up"
                   for touching, broken in zip(rocket.foot_contacts, rocket.legs_broken))
    lines.append(f"feet      {left} / {right}")
    if rocket.impact_speed is not None:
        lines.append(f"impact    {rocket.impact_speed:5.1f} m/s")
    for i, text in enumerate(lines):
        screen.blit(font.render(text, True, TEXT_COLOR), (15, 15 + i * 22))


def draw_result(screen, big_font, font, rocket):
    """The outcome, centered on screen, once the flight is over."""
    if rocket.status == "flying":
        return
    # A dictionary looks up the title and color for each outcome.
    title, color = {"landed": ("LANDED", LANDED_COLOR),
                    "off_pad": ("LANDED OFF PAD", OFF_PAD_COLOR),
                    "crashed": ("CRASHED", CRASHED_COLOR)}[rocket.status]
    message = big_font.render(title, True, color)
    # Up to two short lines under the title: why, then how to try again.
    hints = []
    if rocket.status == "off_pad":
        missed_by = abs(rocket.pad_offset()) - PAD_WIDTH / 2
        hints.append(f"Missed the pad by {missed_by:.1f} m")
    elif rocket.crash_reason:
        hints.append(rocket.crash_reason.capitalize())
    hints.append("Press R to restart")
    # get_rect(center=...) positions an image by its middle instead of its corner.
    center_x, top = screen.get_width() / 2, screen.get_height() / 3
    screen.blit(message, message.get_rect(center=(center_x, top)))
    for i, text in enumerate(hints):
        hint = font.render(text, True, TEXT_COLOR)
        screen.blit(hint, hint.get_rect(center=(center_x, top + 45 + i * 24)))
