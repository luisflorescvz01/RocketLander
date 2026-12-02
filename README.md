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

The game opens on the Home screen, with a choice for each part of it. Esc goes back one
screen; on Home, it quits.

### Fly

Fly the rocket yourself. A menu first sets how the flight starts: altitude, distance from
the pad, vertical and sideways speed, tilt, fuel, and gravity (with Moon, Mars and Earth
presets). Use the arrow keys or the mouse, then press Start, Space or Enter.

In flight, W / S raise and lower the throttle, Z sets it to full and X cuts it, A / D
swivel the engine nozzle. Space pauses, R restarts with the same settings, M goes back to
the menu. The panels show the flight data, and turn amber or red when a value gets
dangerous for landing.

Bring the booster down onto the striped pad and settle on both legs. The legs start
folded and swing open by themselves below 20 m, taking 1.5 s, so come down slowly enough
for them to finish. A foot touching down faster than 5 m/s breaks its leg, which then
holds nothing up. The body holds the fuel, so it explodes if it hits the ground at 8 m/s
or more, whether straight down or by toppling over after a leg gives out.

### Training Lab

Train a new pilot without leaving the game. Set it up on the left (its name, the stage,
the steps, a pilot to start from, which network to keep, the seed) and press START.
Training runs in its own process, 12 rockets at once, while the Lab shows:

- how far along it is, the time left, and the latest and best checkpoint tests;
- charts over the whole training: the landed rate (a line for training, dots for the
  checkpoint tests) and the average reward;
- a strip of the latest 200 episodes, colored by how each one ended;
- the newest checkpoint, flying the training's stage: each time a checkpoint is tested,
  its network takes over at the next episode, so you see the pilot learn.

STOP ends training early and still saves the pilot so far. Training goes on if you leave
the Lab, and closing the game stops it cleanly, saving the pilot.

### Pilots

Every saved pilot, with how it was trained (its stages and steps, the network that was
kept, its settings) and a chart of its checkpoint tests. On the stage chosen at the
bottom (its own to begin with, ← and → for another):

- WATCH (or Enter) shows it flying, live. Space pauses, N skips to the next episode,
  F speeds it up (1x to 8x), and a panel tallies how the episodes ended.
- EVALUATE gives it a fair test: 100 episodes from the same starts as
  `evaluate.py --seed 0`, then a bar per outcome and the averages.
- TRAIN MORE opens the Training Lab, set up to continue it.
- DELETE removes it and its checkpoints, after a second press.

### Stages

Every stage. Built-in ones are look-only (COPY makes your own); yours can be changed,
renamed and deleted. Each setting is left at its default, fixed, or a random range: click
its chip to switch. The preview shows a dozen starts the stage can give, with arrows for
where each one drifts, and lists the settings a picture can't show (fuel, gravity). Your
stages are saved in `stages/`, and every command takes them by name. Leaving unsaved
changes, or deleting, takes a second press.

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
(`stages.py` has Classic, Gentle, Anywhere, Mars, Moon, and Worlds, where the gravity
changes every episode, from the Moon's to Earth's). The same seed always gives the same
series of starts. Your own stages are saved in `stages/<name>.json` (`stage_store.py`), and
every command takes them by name like the built-in ones: `--stage Canyon`. The environment is
registered as `RocketLander-v0`, and can draw itself
with the game's own drawing code (`render_mode="human"` or `"rgb_array"`).

Try a pilot that presses random buttons, then watch it in a window:

```powershell
.\.venv\Scripts\python.exe random_pilot.py
```

```powershell
.\.venv\Scripts\python.exe random_pilot.py --watch --stage Anywhere --episodes 5
```

## Pilots and evaluation

A pilot is anything that turns an observation into an action (`pilots.py`). There are
three so far: `random`, `engine-off`, and a hand-written `autopilot` that sees only what an
AI pilot sees, and lands from every built-in stage. `evaluate.py` measures a pilot over
many episodes, with the same seeded starts for every pilot so the comparison is fair:

```powershell
.\.venv\Scripts\python.exe evaluate.py --pilot autopilot --stage Anywhere
```

Watch it fly, or compare every pilot on every stage in one table:

```powershell
.\.venv\Scripts\python.exe evaluate.py --pilot autopilot --stage Mars --episodes 5 --watch
```

```powershell
.\.venv\Scripts\python.exe evaluate.py --compare
```

| landed (crashed) | Classic | Gentle | Anywhere | Mars | Moon | Worlds |
| --- | --- | --- | --- | --- | --- | --- |
| autopilot | 100% (0%) | 100% (0%) | 99% (0%) | 100% (0%) | 100% (0%) | 100% (0%) |
| random | 0% (53%) | 0% (66%) | 0% (46%) | 0% (2%) | 0% (0%) | 0% (12%) |
| engine-off | 0% (100%) | 0% (100%) | 0% (100%) | 0% (100%) | 0% (100%) | 0% (100%) |

| average reward | Classic | Gentle | Anywhere | Mars | Moon | Worlds |
| --- | --- | --- | --- | --- | --- | --- |
| autopilot | +171 | +169 | +195 | +171 | +172 | +172 |
| random | -239 | -238 | -215 | -307 | -315 | -283 |
| engine-off | -79 | -97 | -92 | -96 | -85 | -91 |

## Rewards

What a learning pilot gets after each decision (`rewards.py`):

| | Reward |
| --- | --- |
| Landed on the pad | +100, plus up to +20 for the center and +20 for a soft touchdown |
| Landed off the pad | +20 |
| Crashed, or flew out of bounds | -100 |
| Every decision | the change in a "potential" (distance to the pad, speed, tilt), minus 0.3 per kg of fuel |

The potential-based shaping guides the pilot toward the pad at every moment, yet its total
over an episode is always (potential at the end) - (potential at the start), so it can't be
farmed by going back and forth. `info["reward_terms"]` shows each term separately. From the
same start, the rewards rank every ending: landed > off pad > timeout > crashed > flew away.

## Training a pilot

`train.py` trains a pilot with PPO (Stable-Baselines3), with several rockets flying at
once, and saves it in `pilots/<name>/`: the network in `model.zip`, and a `pilot.json`
manifest with the stage, steps, seed, rewards and the observation features it sees.

```powershell
.\.venv\Scripts\python.exe train.py --name RL-01 --stage Gentle --steps 1000000 --keep best
```

The best all-round pilot so far is a generalist: 1M steps on Worlds (every gravity from
the Moon's to Earth's), then 1M more on top. It lands 96% on Worlds and 100% on Gentle, and
even copes with gravities heavier than it ever saw (see the experiments below). About 11
minutes in all:

```powershell
.\.venv\Scripts\python.exe train.py --name worlds-1 --stage Worlds --steps 1000000 --keep best
```

```powershell
.\.venv\Scripts\python.exe train.py --name worlds-2 --stage Worlds --steps 1000000 --keep best --start-from worlds-1
```

By default 12 rockets fly at once, each in its own process (using several CPU cores), and
PPO updates the network in batches of 256 decisions. Those defaults come from the
experiments below. `--no-processes`, `--envs` and `--batch-size` change them.

A saved pilot works anywhere a pilot does: evaluate it, watch it, or compare it with the
others (`--compare` includes every saved pilot).

```powershell
.\.venv\Scripts\python.exe evaluate.py --pilot RL-01 --stage Gentle --watch --episodes 5
```

Every 50,000 steps, training saves a checkpoint (`pilots/<name>/checkpoints/`) and tests it
on the same 50 fixed starts, so the results can be compared fairly; `pilot.json` lists every
test. `--keep best` keeps the best-tested checkpoint instead of the final network, since
training can get worse again near the end.

Training also records charts for TensorBoard in `runs/`: outcomes, reward terms, the
checkpoint tests and PPO's own numbers. Open them in your browser at http://localhost:6006:

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir runs
```

`--start-from` continues training a saved pilot's network, on the same stage or another,
under a new name; the saved pilot is left as it was. The new pilot is tested first as it
is, and its steps keep counting from where the first lesson ended, so its learning curve
carries on. `pilot.json` lists its `lessons`: each stage it trained on, and the step it
ended at.

`train()` can also be followed and stopped from elsewhere (the Training Lab does this):
`report` receives plain messages as training goes (started, progress after each round with
the episodes that ended, every checkpoint test, saved), and setting `stop` ends training at
the next step. A stopped pilot is still tested and saved, as it was when it stopped; its
manifest says `stopped_early`. `training_job.py` runs all of this in its own process,
so a window stays smooth while a pilot learns: start a `TrainingJob`, `poll()` its
messages every frame (it never waits), and `stop()` it. PyTorch is only ever loaded in
that training process. `training_progress.py` turns its messages into what a screen
shows: how far along and the time left, the landed rate and reward over the latest 100
episodes as curves, a strip of the latest 200 outcomes, and every checkpoint test.

The `pilots/` and `runs/` folders are kept out of git: each pilot can be trained again from
its manifest.

## What the experiments taught

`experiments.py` compares saved pilots: each one's learning curve (its checkpoint tests,
every 100k steps), a final exam on 200 fresh starts that no pilot has seen before, and,
with `--every-stage` and `--gravity-sweep`, how far its skills carry. In short:

- Bigger batches train faster, up to a point: 256 learned as well as 64 in 60% of the time;
  1,024 became unstable. Hence the defaults.
- One run proves little: the seed alone moved the first 100% by 600k steps.
- Learning isn't a steady climb (98% to 28% and back), so `--keep best` is worth using.
- An easy stage first (a curriculum) didn't help on Anywhere: it was learnable directly.
- Pilots generalize to new positions and speeds, but not to a gravity they never trained
  with. A generalist trained on every gravity, given enough steps, matches the specialists
  and even lands gravities beyond its range.
- Low gravity is the hard direction: on the Moon, pilots tend to settle for touching down
  just beside the pad.

The details follow, with the command for each experiment.

### Comparing training settings

```powershell
.\.venv\Scripts\python.exe experiments.py b64-s0 b64-s1 b256-s0 b256-s1
```

Step 23 trained 1M steps on Gentle with batch sizes 64, 256 and 1,024, two seeds each:

| Batch | Minutes | Final exam (landed) |
| --- | --- | --- |
| 64 | 10.1–10.2 | 100%, 100% |
| 256 | 6.3 | 100%, 100% |
| 1,024 | 4.8–5.2 | 55%, 78% (unstable) |

Two lessons: the seed alone moved the first 100% by about 600k steps, so compare settings
over several seeds; and the landing rate can drop sharply mid-training (98% to 28% and back),
which is why `--keep best` is worth using.

### Lessons: easy stage first (a curriculum)

A Gentle pilot can go on to learn Anywhere with `--start-from`:

```powershell
.\.venv\Scripts\python.exe train.py --name cur-s0 --stage Anywhere --steps 1000000 --start-from b256-s0 --keep best
```

Step 23 compared both ways on the same 2M-step budget, two seeds each: 1M on Gentle then
1M on Anywhere (`cur`), against 2M on Anywhere from scratch (`any`):

| Pilot | First 100% (checkpoints) | Final exam on Anywhere |
| --- | --- | --- |
| any-s0, any-s1 | 1.1M, 1.3M steps | 100%, 100% |
| cur-s0, cur-s1 | 1.6M, 1.8M steps | 100%, 98% |

Here the curriculum didn't pay off: Anywhere turned out to be learnable from scratch, so
starting on Gentle only spent steps. It did start strong (the Gentle pilots already landed
85% on Anywhere, and never dipped), so continuing a pilot you already have is a cheap way
to widen it. A curriculum matters more when the hard stage is too hard to learn at all.

### Generalization: every pilot on every stage

`--every-stage` also flies each pilot on every built-in stage (a star marks the stages it
trained on), to see how far its skills carry:

```powershell
.\.venv\Scripts\python.exe experiments.py b256-s0 any-s0 cur-s1 --every-stage
```

| Landed | Classic | Gentle | Anywhere | Mars | Moon | Worlds |
| --- | --- | --- | --- | --- | --- | --- |
| b256-s0 | 100% | 100%* | 82% | 89% | 12% | 84% |
| b256-s1 | 100% | 100%* | 80% | 80% | 0% | 79% |
| any-s0 | 100% | 100% | 100%* | 80% | 0% | 74% |
| any-s1 | 100% | 100% | 100%* | 0% | 0% | 36% |
| cur-s0 | 100% | 100%* | 100%* | 0% | 0% | 52% |
| cur-s1 | 100% | 100%* | 98%* | 97% | 0% | 78% |

Every pilot here trained on Earth's gravity only. Positions and speeds they never saw
carry over well, but other gravities don't: the Moon fails for all of them, and Mars is
luck (0% to 97%, depending on the seed). The pilots see the gravity, but it never changed
while they trained, so they never learned what it means.

Then specialists (1M steps on one stage) against a generalist (1M steps on Worlds), two
seeds each, with `--keep best`:

| Landed | Classic | Gentle | Anywhere | Mars | Moon | Worlds |
| --- | --- | --- | --- | --- | --- | --- |
| b256-s0 | 100% | 100%* | 82% | 89% | 12% | 84% |
| b256-s1 | 100% | 100%* | 80% | 80% | 0% | 79% |
| mars-s0 | 100% | 78% | 40% | 82%* | 0% | 70% |
| mars-s1 | 100% | 100% | 57% | 100%* | 26% | 94% |
| moon-s0 | 100% | 66% | 15% | 82% | 52%* | 71% |
| moon-s1 | 0% | 0% | 10% | 80% | 56%* | 70% |
| worlds-s0 | 100% | 55% | 30% | 78% | 56% | 84%* |
| worlds-s1 | 0% | 52% | 32% | 72% | 59% | 81%* |

- The Moon is the hard stage, even for its own specialists: about half their flights touch
  down gently but just beside the pad (off_pad, +20 reward), and their learning curves sat
  at 50-60% for the last 500k steps. Landing beside the pad is safe and pays a little, so
  the pilots settled there.
- The generalist does lift the Moon (0-12% for Earth pilots, 56-59%), but pays for it on
  Earth: 52-55% on Gentle against 100% for an Earth specialist. Spreading 1M steps over
  every gravity left it good at none of them yet.
- Classic is a single start, so each pilot either always lands it or never does.

Given another 1M steps with `--start-from` (`worlds2`), the generalist catches up:

| Landed | Classic | Gentle | Anywhere | Mars | Moon | Worlds |
| --- | --- | --- | --- | --- | --- | --- |
| worlds2-s0 | 100% | 100% | 92% | 99% | 68% | 96%* |
| worlds2-s1 | 100% | 100% | 94% | 97% | 70% | 96%* |

### Gravities a pilot never saw

`--gravity-sweep` flies each pilot on Gentle's starts at gravities from 1 to 15 m/s². A
star marks the gravities inside its training range; the others test generalization.

```powershell
.\.venv\Scripts\python.exe experiments.py b256-s0 moon-s0 worlds-s0 worlds2-s0 --gravity-sweep
```

| Landed | 1.0 | 1.62 | 2.5 | 3.71 | 5.0 | 7.5 | 9.81 | 12.0 | 15.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b256-s0 (Earth) | 2% | 12% | 43% | 89% | 100% | 100% | 100%* | 100% | 0% |
| b256-s1 (Earth) | 0% | 0% | 0% | 80% | 100% | 100% | 100%* | 72% | 0% |
| moon-s0 | 36% | 52%* | 70% | 82% | 84% | 76% | 66% | 62% | 0% |
| moon-s1 | 44% | 56%* | 70% | 80% | 82% | 80% | 0% | 0% | 0% |
| worlds-s0 (1M) | 50% | 56%* | 64%* | 78%* | 92%* | 100%* | 55%* | 0% | 0% |
| worlds-s1 (1M) | 51% | 59%* | 62%* | 72%* | 84%* | 96%* | 52%* | 0% | 0% |
| worlds2-s0 (2M) | 50% | 68%* | 84%* | 99%* | 100%* | 100%* | 100%* | 100% | 100% |
| worlds2-s1 (2M) | 48% | 70%* | 87%* | 97%* | 100%* | 100%* | 100%* | 100% | 100% |

- A pilot that only knew one gravity copes with nearby ones and fails far away, in both
  directions: Earth pilots fail on the Moon, Moon pilots fail on Earth.
- The 2M generalist lands every gravity from Mars up, including 12 and 15, which it never
  saw: having learned how gravity changes the flight, it can stretch that a little beyond
  its range (extrapolation). The 1M generalist couldn't: it hadn't really learned it yet.
- Below its range (1.0) every pilot is at 50% or worse, and the Moon is still the weakest
  world inside it: low gravity is the hard direction, with the same land-beside-the-pad
  habit as the Moon specialists.

## Files

| File | What it does |
| --- | --- |
| `physics.py` | The rocket and its world. No pygame, so it can also run without a window. |
| `main.py` | Opens the window and runs the screens. |
| `screens.py` | The screen system: what every screen does, and the App that shows one. |
| `screen_home.py` | The Home screen: a choice for each part of the game. |
| `screen_stages.py` | The Stages screen: look at stages, make and save your own. |
| `preview.py` | A stage's preview: a map of a dozen of its starts. |
| `screen_lab.py` | The Training Lab: set up, start, follow and stop a training. |
| `screen_pilots.py` | The Pilots screen: every trained pilot, its story and its tests. |
| `screen_watch.py` | The Watch screen: a pilot flying live, episode after episode. |
| `charts.py` | Line charts drawn with pygame, for the Pilots screen and the Lab. |
| `screen_flight.py` | The Fly screen: the start menu, then flying (menu, flying, paused). |
| `ui_kit.py` | Building blocks for the screens: buttons, choices, a text box, a scrolling list, and a default / fixed / range editor for one start setting. |
| `scene.py` | Draws the world: camera, grid, ground, pad, rocket, explosion. |
| `art.py` | How the booster is drawn. |
| `hud.py` | The on-screen panels, the result and the controls line. |
| `menu.py` | The start menu: the start settings and the Start button. |
| `fields.py` | Every start setting, defined once: limits, steps and units. |
| `stages.py` | Stages: named starts with fixed values or random ranges. |
| `stage_store.py` | Saves and loads your own stages: `stages/<name>.json`. |
| `effects.py` | The explosion. Visual only, and it never affects the physics. |
| `rocket_env.py` | The Gymnasium environment an AI pilot flies in. |
| `random_pilot.py` | A pilot that acts at random, to try the environment. |
| `pilots.py` | Pilots: the shape every pilot has, plus random and the autopilot. |
| `evaluate.py` | Measures and compares pilots over many seeded episodes, all at once or a little at a time (`Evaluation`). |
| `rewards.py` | What a learning pilot is rewarded for. |
| `train.py` | Trains a pilot with PPO and saves it. |
| `training_job.py` | Training in its own process: messages through a queue, and STOP. |
| `training_progress.py` | What the Training Lab shows, worked out from training's messages. |
| `pilot_store.py` | Saves and loads trained pilots: `pilots/<name>/`. |
| `experiments.py` | Compares trained pilots: learning curves and a final exam. |
| `test_physics.py` | Automated checks for `physics.py`. |
| `test_env.py` | Automated checks for `rocket_env.py`. |
| `test_stages.py` | Automated checks for `fields.py` and `stages.py`. |
| `test_evaluate.py` | Automated checks for `pilots.py` and `evaluate.py`. |
| `test_rewards.py` | Automated checks that the rewards want what we want. |
| `test_learning.py` | Checks that Stable-Baselines3 works with the environment. |
| `test_pilot_store.py` | Automated checks for training, saving and loading pilots. |
| `test_training_progress.py` | Automated checks for the curves, strip and time left. |
| `test_training_job.py` | Automated checks for training in another process. |
| `test_train_reports.py` | Automated checks for training's messages, and stopping it early. |
| `test_experiments.py` | Automated checks for `experiments.py`, and the whole pipeline. |
| `test_game.py` | One player's whole session: a stage, a training, a test, a flight. |
| `test_screens.py` | Automated checks for moving between screens, and the Home screen. |
| `test_charts.py` | Automated checks for chart scaling, ticks and labels. |
| `test_screen_lab.py` | Automated checks for the Lab, with a stand-in job and one real training. |
| `test_screen_pilots.py` | Automated checks for the Pilots screen, and that the game starts without PyTorch. |
| `test_screen_watch.py` | Automated checks for watching: same episodes as evaluate, real time, pause, skip. |
| `test_preview.py` | Automated checks for the preview's starts and map. |
| `test_screen_stages.py` | Automated checks for the Stages screen's rules. |
| `test_stage_store.py` | Automated checks for saved stages, in every command. |
| `test_ui_kit.py` | Automated checks for the text box, the list and the value editor. |

## Progress

- [x] Phase 0: project setup (folder, virtual environment, pygame, git).
- [x] Phase 1: the game: flight and fuel, gimbal steering, landing pad, camera and grid,
      physics split from drawing, tests, landing legs with suspension, crashes and
      explosions, the booster's look, legs that open before landing and give out in a
      crash, the on-screen panels, and a start menu with pause.
- [x] Phase 2: the RL environment: observations, actions and episodes, stages with random
      starts, rendering, pilots and a fair evaluation, a hand-written autopilot, and
      rewards with potential-based shaping.
- [x] Phase 3: learning: a first PPO pilot, saved pilots with manifests, checkpoints
      tested on fixed starts, TensorBoard charts, faster training, continuing a pilot on
      another stage, and experiments on settings, curricula and generalization.
- [x] Phase 4: the Training Lab: screens and a Home screen, your own stages with a
      preview, a Pilots screen to watch, test and continue pilots, training in its own
      process with live charts and the newest checkpoint flying, and STOP.
