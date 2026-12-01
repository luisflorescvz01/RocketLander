# RocketLander

A 2D rocket landing game built from scratch, step by step, and later an AI agent
that learns to land the rocket by itself with reinforcement learning.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Play

```powershell
.\.venv\Scripts\python.exe main.py
```

The game opens on a menu where you choose how the flight starts: altitude, distance from the
pad, vertical and sideways speed, tilt, fuel, and gravity (with Moon, Mars and Earth presets).
Use the arrow keys or the mouse, then press Start, Space or Enter.

In flight, W / S raise and lower the throttle, Z sets it to full and X cuts it, A / D swivel
the engine nozzle. Space pauses, R restarts with the same settings, M goes back to the menu,
Esc quits. The panels show the flight data, and turn amber or red when a value gets
dangerous for landing.

Bring the booster down onto the striped pad and settle on both legs. The legs start
folded and swing open by themselves below 20 m, taking 1.5 s, so come down slowly enough
for them to finish. A foot touching down faster than 5 m/s breaks its leg, which then
holds nothing up. The body holds the fuel, so it explodes if it hits the ground at 8 m/s
or more, whether straight down or by toppling over after a leg gives out.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests in `test_physics.py` check the physics in `physics.py`: gravity, thrust,
fuel, the nozzle, steering, the landing legs (opening, holding the weight, giving out),
crashes and explosions, the start settings and gravity, and that the same inputs always
give the same flight. The tests in `test_env.py` check the AI environment: Gymnasium's own
checker, what the pilot sees and does, every way an episode can end, and seeding.

## The AI environment

`rocket_env.py` wraps the physics in a [Gymnasium](https://gymnasium.farama.org/)
environment, the standard interface for reinforcement learning. Each decision the pilot
sees 13 scaled numbers (position, speeds, tilt, fuel, legs, gravity, ...) and answers with
a throttle and a nozzle command, held for 3 physics frames. An episode ends on a landing,
a crash, flying out of bounds, or after 30 s.

Each episode starts from a stage: fixed values or random ranges for any start setting
(`stages.py` has Classic, Gentle, Anywhere and Mars). The same seed always gives the same
series of starts. The environment is registered as `RocketLander-v0`, and can draw itself
with the game's own drawing code (`render_mode="human"` or `"rgb_array"`).

Try a pilot that presses random buttons, then watch it in a window:

```powershell
.\.venv\Scripts\python.exe random_pilot.py
```

```powershell
.\.venv\Scripts\python.exe random_pilot.py --watch --stage Anywhere --episodes 5
```

## Files

| File | What it does |
| --- | --- |
| `physics.py` | The rocket and its world. No pygame, so it can also run without a window. |
| `main.py` | The game: window, keyboard, game states (menu, flying, paused). |
| `scene.py` | Draws the world: camera, grid, ground, pad, rocket, explosion. |
| `art.py` | How the booster is drawn. |
| `hud.py` | The on-screen panels, the result and the controls line. |
| `menu.py` | The start menu: the start settings and the Start button. |
| `fields.py` | Every start setting, defined once: limits, steps and units. |
| `stages.py` | Stages: named starts with fixed values or random ranges. |
| `effects.py` | The explosion. Visual only, and it never affects the physics. |
| `rocket_env.py` | The Gymnasium environment an AI pilot flies in. |
| `random_pilot.py` | A pilot that acts at random, to try the environment. |
| `test_physics.py` | Automated checks for `physics.py`. |
| `test_env.py` | Automated checks for `rocket_env.py`. |
| `test_stages.py` | Automated checks for `fields.py` and `stages.py`. |

## Progress

- [x] Phase 0: project setup (folder, virtual environment, pygame, git).
- [x] Phase 1: the game: flight and fuel, gimbal steering, landing pad, camera and grid,
      physics split from drawing, tests, landing legs with suspension, crashes and
      explosions, the booster's look, legs that open before landing and give out in a
      crash, the on-screen panels, and a start menu with pause.
- [ ] Phase 2: the RL environment.
- [ ] Phase 3: learning.
