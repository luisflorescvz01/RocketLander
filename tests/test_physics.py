"""Automated checks for the flight physics in physics.py. Run them with: pytest"""

import math

import pytest

from sim.physics import (
    DT, GRAVITY, START_HEIGHT, ROCKET_HEIGHT, DRY_MASS, START_FUEL, MAX_THRUST, MAX_FUEL_FLOW,
    MAX_GIMBAL, GIMBAL_RATE, LEG_SPAN, LEG_DROP, LEG_LENGTH, LEG_STIFFNESS, DEPLOY_HEIGHT, DEPLOY_TIME,
    SETTLE_TIME, EXPLOSION_SPEED, Rocket, StartSettings,
)


def still_rocket():
    """A fresh rocket at the usual height, centered with no sideways drift, legs already open.

    Open legs keep the feet in one place, so these tests check the flight, suspension and
    crashes on their own. The tests for opening the legs start from a plain Rocket().
    """
    rocket = Rocket()
    rocket.x = 0.0
    rocket.vx = 0.0
    rocket.leg_deploy = 1.0
    return rocket


def placed_rocket(height, x=0.0, vx=0.0, angle_degrees=0.0):
    """A rocket whose lowest point is `height` m above the ground, not moving down yet."""
    rocket = still_rocket()
    rocket.x = x
    rocket.vx = vx
    rocket.angle = math.radians(angle_degrees)
    rocket.y = rocket.y - (rocket.clearance() - height)
    return rocket


def fly(rocket, throttle, gimbal_command, seconds):
    """Hold the same controls for a number of seconds (or until the flight ends)."""
    for _ in range(round(seconds / DT)):
        if rocket.status != "flying":
            break
        rocket.step(throttle, gimbal_command)
    return rocket


# --- Gravity ------------------------------------------------------------------

def test_free_fall_time_matches_the_exact_formula():
    rocket = still_rocket()
    drop = rocket.clearance()          # How far the lowest point (the feet) has to fall.
    fly(rocket, 0.0, 0.0, seconds=10)
    # Exact physics: t = sqrt(2h / g). Our 1/60 s steps land within one step of it.
    assert rocket.time == pytest.approx(math.sqrt(2 * drop / GRAVITY), abs=DT)


def test_free_fall_impact_speed_matches_the_exact_formula():
    rocket = still_rocket()
    drop = rocket.clearance()
    fly(rocket, 0.0, 0.0, seconds=10)
    # Exact physics: v = sqrt(2gh).
    assert rocket.impact_speed == pytest.approx(math.sqrt(2 * GRAVITY * drop), abs=0.2)


def test_one_step_of_free_fall_adds_gravity_times_dt_to_the_fall_speed():
    rocket = still_rocket()
    rocket.step(0.0, 0.0)
    assert rocket.vy == pytest.approx(-GRAVITY * DT)


# --- Thrust -------------------------------------------------------------------

def test_hover_throttle_on_a_full_tank_holds_the_rocket_still():
    rocket = still_rocket()
    hover = (DRY_MASS + START_FUEL) * GRAVITY / MAX_THRUST
    assert hover == pytest.approx(0.49, abs=0.01)
    fly(rocket, hover, 0.0, seconds=1)
    # Burning fuel makes it slightly lighter, so it drifts up a tiny bit, but barely moves.
    assert abs(rocket.vy) < 0.1


def test_full_throttle_makes_the_rocket_climb():
    rocket = fly(still_rocket(), 1.0, 0.0, seconds=1)
    assert rocket.vy > 0


# --- Fuel ---------------------------------------------------------------------

def test_full_throttle_burns_1_375_kg_per_second():
    rocket = fly(still_rocket(), 1.0, 0.0, seconds=1)
    assert rocket.fuel == pytest.approx(START_FUEL - MAX_FUEL_FLOW)


def test_a_lighter_rocket_climbs_on_the_full_tank_hover_throttle():
    hover_when_full = (DRY_MASS + START_FUEL) * GRAVITY / MAX_THRUST
    rocket = still_rocket()
    rocket.fuel = START_FUEL / 2       # Half the fuel burned: 15 kg lighter.
    fly(rocket, hover_when_full, 0.0, seconds=1)
    # Same push, less mass: a = F / m - g is about +1.5 m/s², so after 1 s it climbs.
    assert rocket.vy > 1.0


def test_engine_off_burns_no_fuel():
    rocket = fly(still_rocket(), 0.0, 0.0, seconds=1)
    assert rocket.fuel == START_FUEL


def test_empty_tank_gives_no_thrust():
    rocket = still_rocket()
    rocket.fuel = 0.0
    rocket.step(1.0, 0.0)              # Full throttle, but nothing to burn.
    assert rocket.vy == pytest.approx(-GRAVITY * DT)


# --- Gimbal (the nozzle) ------------------------------------------------------

def test_nozzle_moves_at_most_gimbal_rate_per_step():
    rocket = still_rocket()
    rocket.step(0.5, 1.0)              # Ask for full right.
    assert rocket.gimbal == pytest.approx(GIMBAL_RATE * DT)    # 0.5 degrees, not 12.


def test_nozzle_stops_at_its_limit():
    rocket = fly(still_rocket(), 0.5, 1.0, seconds=2)          # Long enough to reach it.
    assert rocket.gimbal == pytest.approx(MAX_GIMBAL)


def test_out_of_range_controls_are_clamped():
    rocket = still_rocket()
    rocket.step(5.0, -9.0)
    assert rocket.throttle == 1.0
    assert rocket.gimbal == pytest.approx(-GIMBAL_RATE * DT)   # One normal step left.


# --- Steering -----------------------------------------------------------------

def test_nozzle_right_turns_the_nose_right():
    rocket = fly(still_rocket(), 0.5, 1.0, seconds=0.25)
    assert rocket.spin > 0             # Positive spin = clockwise = nose to the right.
    assert rocket.angle > 0


def test_steering_left_is_the_mirror_image_of_steering_right():
    right = fly(still_rocket(), 0.5, 1.0, seconds=1)
    left = fly(still_rocket(), 0.5, -1.0, seconds=1)
    assert left.angle == pytest.approx(-right.angle)
    assert left.x == pytest.approx(-right.x)
    assert left.y == pytest.approx(right.y)


def test_engine_off_means_no_steering():
    rocket = fly(still_rocket(), 0.0, 1.0, seconds=0.5)
    assert rocket.gimbal > 0           # The nozzle still swivels...
    assert rocket.spin == 0.0          # ...but with no thrust there is no torque.


# --- Legs ---------------------------------------------------------------------

def test_upright_feet_are_symmetric_and_below_the_body():
    rocket = still_rocket()
    (left_x, left_y), (right_x, right_y) = rocket.feet()
    assert left_x == pytest.approx(-right_x)               # Mirror images around x = 0.
    assert left_y == pytest.approx(right_y)                # Same height when upright.
    lowest_corner = min(y for _, y in rocket.corners())
    assert left_y < lowest_corner                          # The feet touch the ground first.
    assert rocket.clearance() == pytest.approx(left_y)


def test_tilting_right_swings_the_stance_to_the_left():
    rocket = still_rocket()
    rocket.angle = math.radians(10)                        # Nose leans right...
    assert rocket.stance_center()[0] < 0                   # ...so the feet swing left.
    assert rocket.pad_offset() == pytest.approx(rocket.stance_center()[0])


# --- Suspension and landing ---------------------------------------------------

def test_a_gentle_drop_on_the_pad_settles_and_lands():
    rocket = fly(placed_rocket(0.3), 0.0, 0.0, seconds=10)
    assert rocket.status == "landed"


def test_landing_waits_for_a_calm_moment_on_both_feet():
    rocket = placed_rocket(0.3)
    both_down_at = None
    for _ in range(round(10 / DT)):        # At most 10 s, so a rocket that never settles
        if rocket.status != "flying":      # fails this test instead of hanging it forever.
            break
        rocket.step(0.0, 0.0)
        if both_down_at is None and all(rocket.foot_contacts):
            both_down_at = rocket.time
    assert rocket.status == "landed"
    # Not landed the instant the feet touch, but only after SETTLE_TIME of calm.
    assert rocket.time - both_down_at >= SETTLE_TIME - DT


def test_the_legs_hold_the_weight_with_a_small_compression():
    rocket = fly(placed_rocket(0.3), 0.0, 0.0, seconds=10)
    weight = (DRY_MASS + rocket.fuel) * GRAVITY
    compression = -rocket.feet()[0][1]          # How far a foot is pressed into the ground.
    # At rest each spring carries half the weight: k x compression = weight / 2.
    assert compression == pytest.approx(weight / 2 / LEG_STIFFNESS, abs=0.02)


def test_a_hard_touchdown_breaks_a_leg():
    rocket = fly(placed_rocket(3.0), 0.0, 0.0, seconds=10)     # Hits at about 7.7 m/s.
    assert rocket.status == "crashed"
    assert "leg" in rocket.crash_reason


def test_a_slightly_tilted_touchdown_rocks_onto_both_feet():
    rocket = fly(placed_rocket(0.3, angle_degrees=8), 0.0, 0.0, seconds=10)
    assert rocket.status == "landed"
    assert abs(rocket.tilt()) < math.radians(2)               # The legs set it upright.


def test_a_badly_tilted_touchdown_tips_over():
    # Past about 20 degrees (atan(2.2 / 6.2)) the center of mass is beyond the lower foot.
    rocket = fly(placed_rocket(0.3, angle_degrees=40), 0.0, 0.0, seconds=10)
    assert rocket.status == "crashed"
    assert "body" in rocket.crash_reason


def test_friction_stops_a_sideways_touchdown():
    rocket = fly(placed_rocket(0.3, vx=2.0), 0.0, 0.0, seconds=10)
    assert rocket.status == "landed"
    assert rocket.vx == pytest.approx(0.0, abs=0.6)


def test_a_calm_landing_away_from_the_pad_is_off_pad():
    rocket = fly(placed_rocket(0.3, x=-10.0), 0.0, 0.0, seconds=10)
    assert rocket.status == "off_pad"


# --- After a crash --------------------------------------------------------------

def crash_then_watch(rocket, seconds):
    """Fly until the crash, then keep stepping for `seconds`.

    Returns how deep the hull (not the feet: broken legs may collapse) ever sank, m.
    """
    fly(rocket, 0.0, 0.0, seconds=10)
    assert rocket.status == "crashed"
    deepest = 0.0
    for _ in range(round(seconds / DT)):
        rocket.step(1.0, 1.0)                   # Full controls: a wreck must ignore them.
        deepest = min(deepest, min(y for _, y in rocket.corners()))
        # Checked every frame, not just at the end: a broken leg never touches the ground.
        for broken, touching in zip(rocket.legs_broken, rocket.foot_contacts):
            assert not (broken and touching)
    return deepest


def test_a_wreck_keeps_rolling_over_after_the_crash():
    # Sliding in sideways breaks a leg while still fairly upright...
    rocket = fly(placed_rocket(2.0, vx=-8.0, angle_degrees=-20), 0.0, 0.0, seconds=10)
    assert "leg" in rocket.crash_reason
    assert abs(rocket.tilt()) < math.radians(30)
    deepest = crash_then_watch(rocket, seconds=4)
    # ...and then the wreck, still simulated, rolls over onto its side...
    assert abs(rocket.tilt()) > math.radians(60)
    # ...where it rests on its hull, which must not sink into the ground...
    assert deepest > -0.3
    # ...and the wreck still keeps track of its feet: a broken leg touches nothing, an
    # intact one touches the ground exactly when its foot is down there.
    for broken, touching, (_, foot_y) in zip(rocket.legs_broken, rocket.foot_contacts,
                                            rocket.feet()):
        assert touching == (not broken and foot_y <= 0)


def test_a_wreck_ignores_the_controls():
    rocket = placed_rocket(3.0)                 # A hard drop breaks a leg.
    fly(rocket, 0.0, 0.0, seconds=10)
    fuel, gimbal = rocket.fuel, rocket.gimbal
    crash_then_watch(rocket, seconds=1)
    assert rocket.throttle == 0.0
    assert rocket.fuel == fuel                  # Nothing burned...
    assert rocket.gimbal == gimbal              # ...and the nozzle didn't move.


def test_a_wreck_comes_to_rest_on_the_ground_without_sinking_through():
    rocket = still_rocket()                     # Free fall from the start: a 27 m/s impact.
    deepest = crash_then_watch(rocket, seconds=8)
    assert rocket.status == "crashed"           # Still a crash, however it ends up lying.
    assert math.hypot(rocket.vx, rocket.vy) < 0.1
    assert abs(rocket.spin) < 0.1
    assert deepest > -0.3                       # The hull's springs sink a little, never through.


# --- How hard a crash was -------------------------------------------------------

def test_crash_speed_is_how_fast_the_leg_hit():
    rocket = fly(placed_rocket(3.0), 0.0, 0.0, seconds=10)
    # Exact physics for a 3 m drop: sqrt(2gh), about 7.7 m/s.
    assert rocket.crash_speed == pytest.approx(math.sqrt(2 * GRAVITY * 3.0), abs=0.1)


def test_legs_giving_out_on_a_short_drop_leave_a_wreck_that_does_not_explode():
    rocket = fly(placed_rocket(1.6), 0.0, 0.0, seconds=10)    # About 5.6 m/s: legs break.
    assert rocket.status == "crashed"
    crash_then_watch(rocket, seconds=3)
    # The body then drops the last 1.2 m onto the ground, but not fast enough to explode.
    assert rocket.body_impact_speed < EXPLOSION_SPEED
    assert not rocket.exploded()


def test_a_hard_hit_breaks_the_legs_and_then_the_body_explodes():
    rocket = fly(placed_rocket(4.0), 0.0, 0.0, seconds=10)    # About 8.9 m/s.
    assert "leg" in rocket.crash_reason
    assert rocket.crash_speed >= EXPLOSION_SPEED   # The legs hit hard enough to explode...
    assert not rocket.exploded()          # ...but legs hold no fuel, so nothing blows up yet...
    crash_then_watch(rocket, seconds=1)
    assert rocket.body_impact_speed >= EXPLOSION_SPEED
    assert rocket.exploded()              # ...until the body smashes down a moment later.


def test_a_tipping_rocket_slams_its_nose_down_hard_enough_to_explode():
    # Falling over, the nose swings around the foot and hits much faster than
    # the rocket's center is moving, like a real booster tipping over.
    rocket = fly(placed_rocket(0.3, angle_degrees=40), 0.0, 0.0, seconds=10)
    assert "body" in rocket.crash_reason
    assert rocket.exploded()


def test_only_crashed_rockets_can_have_exploded():
    flying = still_rocket()
    landed = fly(placed_rocket(0.3), 0.0, 0.0, seconds=10)
    assert not flying.exploded()
    assert landed.status == "landed" and not landed.exploded()


# --- Opening the legs -----------------------------------------------------------

def stowed_rocket(height):
    """A fresh rocket, legs still stowed, whose lowest point is `height` m up, not moving."""
    rocket = Rocket()
    rocket.x = 0.0
    rocket.vx = 0.0
    rocket.y = rocket.y - (rocket.clearance() - height)
    return rocket


def hover_throttle(rocket):
    """The throttle that holds this rocket still right now."""
    return (DRY_MASS + rocket.fuel) * GRAVITY / MAX_THRUST


def body_bottom_y(rocket):
    """World height of the middle of the body's bottom edge, m."""
    return rocket.base()[1]


def test_a_new_rocket_starts_with_its_legs_stowed_along_the_body():
    rocket = Rocket()
    assert rocket.leg_deploy == 0.0
    # Folded up, both feet are higher than the bottom of the body...
    assert all(y > body_bottom_y(rocket) for _, y in rocket.feet())
    # ...so the lowest point is the body itself, at the starting height.
    assert rocket.clearance() == pytest.approx(START_HEIGHT)


def test_open_legs_put_the_feet_exactly_where_leg_span_and_leg_drop_say():
    rocket = Rocket()
    rocket.leg_deploy = 1.0
    (left_x, left_y), (right_x, right_y) = rocket.feet()
    foot_y = rocket.y - ROCKET_HEIGHT / 2 - LEG_DROP
    assert left_x == pytest.approx(rocket.x - LEG_SPAN)
    assert right_x == pytest.approx(rocket.x + LEG_SPAN)
    assert left_y == pytest.approx(foot_y)
    assert right_y == pytest.approx(foot_y)


def test_each_leg_is_a_rigid_strut_from_its_hinge_to_its_foot():
    rocket = Rocket()
    rocket.angle = math.radians(25)              # Tilted, so the check isn't only upright.
    for deploy in (0.0, 0.3, 0.6, 1.0):
        rocket.leg_deploy = deploy
        for hinge, foot in zip(rocket.hinges(), rocket.feet()):
            assert math.dist(hinge, foot) == pytest.approx(LEG_LENGTH)


def test_the_legs_stay_stowed_high_up():
    rocket = stowed_rocket(DEPLOY_HEIGHT + 5)
    fly(rocket, hover_throttle(rocket), 0.0, seconds=2)
    assert rocket.leg_deploy == 0.0


def test_the_legs_start_opening_as_the_rocket_drops_below_deploy_height():
    rocket = stowed_rocket(DEPLOY_HEIGHT + 0.5)
    while rocket.leg_deploy == 0.0:              # Free fall until they start to move.
        rocket.step(0.0, 0.0)
        assert rocket.time < 2, "the legs never started opening"
    # The lowest point (still the body: the legs barely moved) has just passed DEPLOY_HEIGHT.
    assert DEPLOY_HEIGHT - 0.2 < body_bottom_y(rocket) < DEPLOY_HEIGHT


def test_opening_takes_deploy_time():
    rocket = stowed_rocket(DEPLOY_HEIGHT - 5)
    started = None
    while rocket.leg_deploy < 1.0:
        rocket.step(hover_throttle(rocket), 0.0)   # Hover, so nothing touches the ground.
        if started is None and rocket.leg_deploy > 0:
            started = rocket.time - DT             # It began during this step.
        assert rocket.time < 5, "the legs never finished opening"
    assert rocket.time - started == pytest.approx(DEPLOY_TIME, abs=DT)


def test_once_started_the_legs_keep_opening_even_back_above_deploy_height():
    rocket = stowed_rocket(DEPLOY_HEIGHT - 0.5)
    rocket.step(0.0, 0.0)                          # They start opening...
    assert rocket.leg_deploy > 0
    fly(rocket, 1.0, 0.0, seconds=2)               # ...then full throttle climbs back up...
    assert rocket.clearance() > DEPLOY_HEIGHT
    assert rocket.leg_deploy == 1.0                # ...and they still finish, never folding.


def test_the_feet_only_reach_below_the_body_late_in_the_opening():
    # Swinging from straight up to down and out, a foot is above the body's bottom for most
    # of the swing. Before about 77% open, the body would touch the ground first.
    rocket = Rocket()
    rocket.leg_deploy = 0.7
    assert rocket.feet()[0][1] > body_bottom_y(rocket)
    rocket.leg_deploy = 0.85
    assert rocket.feet()[0][1] < body_bottom_y(rocket)


def test_touching_down_with_stowed_legs_is_a_crash():
    rocket = fly(stowed_rocket(0.3), 0.0, 0.0, seconds=10)
    assert rocket.status == "crashed"
    assert "body" in rocket.crash_reason


def test_free_falling_from_the_start_crashes_before_the_legs_finish_opening():
    rocket = fly(Rocket(), 0.0, 0.0, seconds=10)
    assert rocket.status == "crashed"
    assert "body" in rocket.crash_reason
    assert 0 < rocket.leg_deploy < 1


def test_a_slow_descent_opens_the_legs_in_time_and_lands():
    rocket = Rocket()
    rocket.x = rocket.vx = 0.0
    for _ in range(round(60 / DT)):
        if rocket.status != "flying":
            break
        # A simple autopilot: push harder when falling faster than 1.5 m/s, softer when slower.
        mass = DRY_MASS + rocket.fuel
        rocket.step((mass * GRAVITY + mass * 2.0 * (-1.5 - rocket.vy)) / MAX_THRUST, 0.0)
    assert rocket.leg_deploy == 1.0
    assert rocket.status == "landed"


def test_a_wrecks_legs_stay_as_they_were_when_it_crashed():
    rocket = fly(Rocket(), 0.0, 0.0, seconds=10)   # Crashes with the legs half open.
    deploy = rocket.leg_deploy
    crash_then_watch(rocket, seconds=2)
    assert rocket.leg_deploy == deploy


# --- Legs that give out ----------------------------------------------------------

def one_leg_breaks_first():
    """Tilted right and sliding right: the right foot hits first, and too fast."""
    return placed_rocket(1.0, vx=3.0, angle_degrees=10)


def test_a_landing_never_breaks_a_leg_or_touches_the_body():
    rocket = fly(placed_rocket(0.3), 0.0, 0.0, seconds=10)
    assert rocket.status == "landed"
    assert rocket.legs_broken == [False, False]
    assert rocket.body_impact_speed is None


def test_only_the_leg_that_hits_too_fast_gives_out():
    rocket = fly(one_leg_breaks_first(), 0.0, 0.0, seconds=10)
    assert "leg" in rocket.crash_reason
    assert rocket.legs_broken == [False, True]     # The right one only.


def test_the_wreck_falling_onto_its_other_leg_breaks_that_one_too():
    rocket = fly(one_leg_breaks_first(), 0.0, 0.0, seconds=10)
    crash_then_watch(rocket, seconds=4)
    assert rocket.legs_broken == [True, True]


def test_after_a_leg_gives_out_the_rocket_topples_and_the_body_explodes():
    rocket = fly(one_leg_breaks_first(), 0.0, 0.0, seconds=10)
    assert not rocket.exploded()
    crash_then_watch(rocket, seconds=4)
    assert abs(rocket.tilt()) > math.radians(60)   # Lying on its side...
    assert rocket.exploded()                       # ...after the body slammed down.


def test_broken_legs_hold_nothing_up_so_the_body_sits_on_the_ground():
    rocket = fly(placed_rocket(1.6), 0.0, 0.0, seconds=10)     # Both legs give out.
    assert rocket.legs_broken == [True, True]
    crash_then_watch(rocket, seconds=3)
    assert rocket.foot_contacts == [False, False]  # A broken leg touches nothing...
    lowest_corner = min(y for _, y in rocket.corners())
    assert -0.2 < lowest_corner <= 0.0             # ...so the hull rests on the ground itself.


# --- Start settings ------------------------------------------------------------

def test_a_rocket_without_settings_starts_with_the_defaults():
    assert vars(Rocket()) == vars(Rocket(StartSettings()))


def test_every_start_setting_is_applied():
    settings = StartSettings(height=60, x=8, vx=-3, vy=-5, angle=0, fuel=12, gravity=3.71)
    rocket = Rocket(settings)
    assert rocket.clearance() == pytest.approx(60)
    assert rocket.x == 8
    assert rocket.vx == -3
    assert rocket.vy == -5
    assert rocket.fuel == 12
    assert rocket.gravity == 3.71
    assert rocket.settings == settings      # Kept, so a restart can use the same settings.


def test_the_start_angle_is_given_in_degrees():
    rocket = Rocket(StartSettings(angle=20))
    assert rocket.angle == pytest.approx(math.radians(20))


def test_a_tilted_start_still_puts_the_lowest_point_at_the_start_height():
    rocket = Rocket(StartSettings(height=30, angle=-25))
    assert rocket.clearance() == pytest.approx(30)


@pytest.mark.parametrize("gravity", [9.81, 3.71, 1.62])      # Earth, Mars, the Moon.
def test_free_fall_follows_the_chosen_gravity(gravity):
    rocket = Rocket(StartSettings(x=0, vx=0, gravity=gravity))
    rocket.leg_deploy = 1.0                 # Open legs, so the feet stay where they are.
    drop = rocket.clearance()
    fly(rocket, 0.0, 0.0, seconds=20)
    # Exact physics: t = sqrt(2h / g). Weaker gravity, longer fall.
    assert rocket.time == pytest.approx(math.sqrt(2 * drop / gravity), abs=DT)


def test_hovering_takes_less_throttle_in_weaker_gravity():
    rocket = Rocket(StartSettings(x=0, vx=0, gravity=3.71))
    hover = (DRY_MASS + START_FUEL) * 3.71 / MAX_THRUST     # About 0.19, not 0.49.
    fly(rocket, hover, 0.0, seconds=1)
    assert abs(rocket.vy) < 0.1


def test_restarting_from_a_rockets_settings_gives_the_same_start():
    first = Rocket(StartSettings(height=25, vy=-4, angle=10, gravity=5.0))
    fly(first, 0.7, 1.0, seconds=2)         # Fly it a bit...
    again = Rocket(first.settings)          # ...then start over the same way.
    # Flying must not have changed the settings: a brand-new copy gives the same start.
    fresh = Rocket(StartSettings(height=25, vy=-4, angle=10, gravity=5.0))
    assert vars(again) == vars(fresh)


# --- Determinism --------------------------------------------------------------

def test_same_inputs_always_give_the_same_flight():
    def scripted_flight():
        rocket = still_rocket()
        for i in range(600):
            rocket.step(0.4 + 0.3 * math.sin(i / 20), math.sin(i / 35))
        return rocket

    # vars() lists every attribute, so the whole state must match exactly, not approximately.
    assert vars(scripted_flight()) == vars(scripted_flight())
