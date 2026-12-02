"""The Watch screen: a pilot flies, live, episode after episode, with its results tallied.

The flying is the same as in evaluate.py: one environment, seeded once, and the pilot
deciding every DECISION_FRAMES physics frames. At 60 frames a second that's real time,
and with the same seed the episodes are exactly the ones `evaluate.py --seed 0` counts.

Watcher holds the flying (no drawing), so tests can run it frame by frame. The screen
draws it, and loads the pilot: the first time that loads PyTorch, which takes a few
seconds, so it shows "Loading..." first.
"""

from collections import Counter

import pygame

from effects import Explosion
from evaluate import OUTCOMES, PILOTS
from hud import (
    LABEL_COLOR, MARGIN, PADDING, PANEL_WIDTH, PANELS_BOTTOM, VALUE_COLOR, WATCH_CONTROLS,
    draw_controls, draw_hud, draw_result, header, message_panel, panel, row,
)
from physics import DT
from pilot_store import PILOTS_FOLDER
from pilots import TrainedPilot
from rocket_env import DECISION_FRAMES, RocketLanderEnv
from scene import Camera, draw_scene
from screens import Screen

RESULT_FRAMES = 90           # How long a result stays up before the next episode: 1.5 s.
SPEEDS = [1, 2, 4, 8]        # F cycles through these: decisions run this many times faster.


class Watcher:
    """A pilot flying one episode after another from a stage, one game frame at a time."""

    def __init__(self, pilot, stage, seed=0):
        self.pilot = pilot
        self.stage = stage
        self.env = RocketLanderEnv(stage, feature_names=pilot.feature_names)
        self.seed = seed
        self.episode = 0         # How many episodes have started.
        self.tally = Counter()   # Outcomes of the episodes flown to the end.
        self.speed = 1
        self.paused = False
        # Physics frames owed: each game frame adds `speed`, and every DECISION_FRAMES of them
        # make one decision. Whole numbers, because adding 2/3 thirty times in floating
        # point gives 19.999..., not 20: a decision would go missing.
        self.due = 0
        self.start_episode()

    def start_episode(self):
        # Only the very first reset is seeded: the stage then draws every start in turn,
        # the same series evaluate() flies.
        self.observation, _ = self.env.reset(seed=self.seed if self.episode == 0 else None)
        self.pilot.reset()
        self.episode = self.episode + 1
        self.outcome = None      # Set when the episode ends.
        self.result_frames = 0
        self.explosion = None
        self.due = 0

    @property
    def rocket(self):
        return self.env.rocket

    def frame(self):
        """Move on by one game frame: maybe a decision, then the explosion, then maybe the
        next episode once the result has been up long enough."""
        if self.paused:
            return
        if self.outcome is None:
            self.due = self.due + self.speed
            while self.due >= DECISION_FRAMES and self.outcome is None:
                self.due = self.due - DECISION_FRAMES
                self.decide()
        else:
            self.result_frames = self.result_frames + 1
            if self.result_frames >= RESULT_FRAMES:
                self.start_episode()
                return
        if self.explosion is None and self.rocket.exploded():
            self.explosion = Explosion(self.rocket.x, self.rocket.y)
        if self.explosion is not None:
            self.explosion.update(DT, (self.rocket.x, self.rocket.y))

    def decide(self):
        """One decision: the pilot acts, and the environment flies it."""
        action = self.pilot.act(self.observation)
        self.observation, _, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            self.outcome = info["outcome"]
            self.tally[self.outcome] += 1

    def skip(self):
        """Give up on this episode (it isn't counted) and start the next one."""
        self.start_episode()

    def faster(self):
        self.speed = SPEEDS[(SPEEDS.index(self.speed) + 1) % len(SPEEDS)]


def load_pilot(name, folder=PILOTS_FOLDER):
    """A built-in pilot (like the autopilot) by name, or else a trained one from `folder`."""
    return PILOTS[name]() if name in PILOTS else TrainedPilot(name, folder)


class WatchScreen(Screen):

    def __init__(self, app):
        super().__init__(app)
        self.camera = Camera()
        self.watcher = None
        self.request = None      # (pilot name, stage) to load once "Loading..." is shown.
        self.shown_loading = False
        self.problem = None

    def watch(self, pilot_name, stage, folder=PILOTS_FOLDER):
        """Watch this pilot fly this stage. The pilot is loaded on the next frames."""
        self.request = (pilot_name, stage, folder)
        self.watcher = None
        self.shown_loading = False
        self.problem = None
        self.app.show("watch")

    def update(self):
        if self.request and self.shown_loading:
            name, stage, folder = self.request
            self.request = None
            try:
                self.watcher = Watcher(load_pilot(name, folder), stage)
            except (FileNotFoundError, ValueError) as problem:
                self.problem = str(problem)
        elif self.watcher:
            self.watcher.frame()

    def handle(self, event):
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self.watcher = None              # Let the pilot and its network go.
            self.app.show("pilots")
        elif self.watcher is None:
            return
        elif event.key == pygame.K_SPACE:
            self.watcher.paused = not self.watcher.paused
        elif event.key == pygame.K_n:
            self.watcher.skip()
        elif event.key == pygame.K_f:
            self.watcher.faster()

    def draw(self, surface):
        fonts = self.app.fonts
        watcher = self.watcher
        if watcher is None:
            surface.fill((225, 235, 240))
            if self.problem:
                message_panel(surface, fonts, "CAN'T LOAD THE PILOT", (180, 50, 40),
                              [self.problem], "ESC BACK TO PILOTS")
            else:
                name = self.request[0] if self.request else ""
                message_panel(surface, fonts, "LOADING...", LABEL_COLOR,
                              [f"Loading {name} and its network."], "THIS TAKES A MOMENT")
                self.shown_loading = True
            draw_controls(surface, fonts, WATCH_CONTROLS)
            return
        self.camera.follow(watcher.rocket)
        draw_scene(surface, self.camera, watcher.rocket, watcher.explosion,
                   self.app.small_font, PANELS_BOTTOM)
        draw_hud(surface, fonts, watcher.rocket)
        self.draw_tally(surface, fonts, watcher)
        if watcher.outcome is not None:
            draw_result(surface, fonts, watcher.rocket, watcher.outcome,
                        footer="NEXT EPISODE IN A MOMENT  ·  N SKIP")
        elif watcher.paused:
            message_panel(surface, fonts, "PAUSED", LABEL_COLOR, [], "SPACE TO GO ON")
        draw_controls(surface, fonts, WATCH_CONTROLS)

    def draw_tally(self, surface, fonts, watcher):
        """Under the flight panel: who's flying where, and how its episodes ended."""
        x, y = MARGIN, PANELS_BOTTOM + 8
        rows = [outcome for outcome in OUTCOMES]
        panel(surface, x, y, 2 * 24 + 6 + (len(rows) + 2) * 22 + PADDING, PANEL_WIDTH)
        y = header(surface, fonts, x, y + 4, "WATCHING", f"{watcher.speed}x SPEED")
        y = row(surface, fonts, x, y, "Pilot", watcher.pilot.name)
        y = row(surface, fonts, x, y, "Stage", getattr(watcher.stage, "name", "fixed"))
        finished = sum(watcher.tally.values())
        y = header(surface, fonts, x, y + 4, "EPISODES", f"{finished} FLOWN")
        for outcome in rows:
            count = watcher.tally[outcome]
            share = f"{count / finished:.0%}" if finished else "-"
            y = row(surface, fonts, x, y, outcome.replace("_", " "), f"{count}  {share:>4}",
                    VALUE_COLOR if count else LABEL_COLOR)
