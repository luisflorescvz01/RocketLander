"""The Training Lab: set up a new pilot's training, start it, follow it, stop it.

On the left, the setup: the pilot's name, the stage, how many steps, a pilot to start from
(or a new network), which network to keep, and the seed. START runs a TrainingJob (training
in its own process, so the window stays smooth). On the right, how it's going, worked out
by TrainingProgress from the job's messages: the numbers at the top, then charts of the
landed rate and the reward over the whole training, the checkpoint tests, and a strip of
the latest episodes' outcomes. Beside them, the newest checkpoint flies the stage: each
time a checkpoint is tested, its network takes over (loaded in a background thread, since
the first one loads PyTorch). STOP ends training early: the pilot so far is still tested
and saved.

Training goes on if you leave the Lab, and the Lab catches up on its messages when you're
back. Closing the game stops it cleanly (see close()): the pilot is saved, and no training
is left running unseen.
"""

import threading
import time

import pygame

from charts import Axes, Series, draw_chart, steps_text, value_axis
from hud import (
    CRASHED_COLOR, DANGER_COLOR, GOOD_COLOR, LAB_CONTROLS, LABEL_COLOR, LANDED_COLOR, MARGIN,
    OFF_PAD_COLOR, PADDING, TRACK_COLOR, VALUE_COLOR, WARN_COLOR, draw_controls, header, panel,
    wrap,
)
from pilot_store import NAME_PATTERN, PILOTS_FOLDER, checkpoint_path, list_pilots, pilot_folder
from scene import GROUND_COLOR, GROUND_Y, HEIGHT, SKY_COLOR, WIDTH, Camera, draw_scene
from screen_watch import Watcher
from screens import Screen
from stage_store import STAGES_FOLDER, all_stages
from training_job import TrainingJob
from training_progress import STRIP, TrainingProgress, duration_text
from ui_kit import NAME_CHARACTERS, Button, TextInput, arrow_button, hit, small_button

SETUP_WIDTH = 360
STATUS_LEFT = MARGIN + SETUP_WIDTH + MARGIN
STATUS_WIDTH = WIDTH - MARGIN - STATUS_LEFT
PANEL_HEIGHT = GROUND_Y - 12 - MARGIN
STATUS_HEIGHT = 200
ROW = 40                     # Pixels per setup row.
BUTTON_HEIGHT = 34

LEARN_TOP = MARGIN + STATUS_HEIGHT + MARGIN   # The charts and the viewport, below.
LEARN_HEIGHT = GROUND_Y - 12 - LEARN_TOP
VIEW_WIDTH = 320             # The viewport, right of the charts.
CHARTS_WIDTH = STATUS_WIDTH - VIEW_WIDTH - MARGIN
VIEW_LEFT = STATUS_LEFT + CHARTS_WIDTH + MARGIN
TRAINING_LINE_COLOR = (120, 190, 150)        # The training curve: a lighter green...
TEST_LINE_COLOR = LANDED_COLOR               # ...than the checkpoint tests on top of it.
REWARD_LINE_COLOR = (225, 140, 50)
OUTCOME_COLORS = {"landed": LANDED_COLOR, "off_pad": OFF_PAD_COLOR, "crashed": CRASHED_COLOR,
                  "out_of_bounds": (140, 100, 165), "timeout": (160, 170, 175)}

VIEW_SPEED = 2              # The viewport flies twice as fast as real time: more episodes.
VIEW_HEIGHT = round((VIEW_WIDTH - 2 * PADDING) * HEIGHT / WIDTH)   # The window's shape.

STEP_CHOICES = [100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000]
# How the Lab trains: the command line's defaults, chosen by the step 23 experiments.
ENVS, PROCESSES, PPO_SETTINGS = 12, True, {"batch_size": 256}
CLOSE_WAIT = 120             # Seconds to wait for a stopped training to save, on closing.


def pilot_name_problem(text, folder=PILOTS_FOLDER):
    """What's wrong with a name for a new pilot, or None."""
    if not NAME_PATTERN.fullmatch(text):
        return "Letters, digits, - and _ (up to 32)"
    if pilot_folder(text, folder).exists():
        return "There's a pilot with this name already"
    return None


def strip_bars(outcomes, rect, capacity=STRIP):
    """The outcome strip: a (rectangle, color) per outcome, oldest on the left, the newest
    against the right edge, each 1/capacity of the width. A strip that isn't full yet
    fills from the right, like a queue moving left."""
    width = rect.width / capacity
    first = rect.right - len(outcomes) * width
    return [(pygame.Rect(round(first + i * width), rect.top,
                         max(1, round(first + (i + 1) * width) - round(first + i * width)),
                         rect.height), OUTCOME_COLORS[outcome])
            for i, outcome in enumerate(outcomes)]


def load_network(path, steps):
    """A pilot flown by the network saved at `path`. Imports PyTorch (slow the first time)."""
    from stable_baselines3 import PPO

    from pilots import NetworkPilot

    return NetworkPilot(PPO.load(path, device="cpu"), name=f"{steps:,} steps")


def first_free_name(folder=PILOTS_FOLDER):
    """RL-01, RL-02, ...: the first one no pilot has yet."""
    taken = set(list_pilots(folder))
    number = 1
    while f"RL-{number:02d}" in taken:
        number = number + 1
    return f"RL-{number:02d}"


class LabScreen(Screen):

    def __init__(self, app, folder=PILOTS_FOLDER, stages_folder=STAGES_FOLDER,
                 make_job=TrainingJob, load_checkpoint=load_network):
        super().__init__(app)
        self.folder = folder
        self.stages_folder = stages_folder
        self.make_job = make_job     # Tests give a stand-in, to run without a real process...
        self.load_checkpoint = load_checkpoint   # ...and one for loading a network.
        self.view_camera = Camera()
        self.view_picture = None     # The viewport is drawn full size here, then scaled down.
        self.clear_view()
        self.job = None
        self.progress = None
        self.stopping = False
        self.name_box = TextInput((MARGIN + PADDING + 110, 50, 230, 30), allowed=NAME_CHARACTERS,
                                  check=lambda text: pilot_name_problem(text, self.folder))
        self.choices = {}            # Setting -> (the values it can take, which one).
        self.buttons = []
        self.message, self.message_color = "", LABEL_COLOR

    # --- Setting up ------------------------------------------------------------------------------

    def enter(self):
        if self.job is None:
            self.reset_setup(keep_choices=bool(self.choices))

    def reset_setup(self, keep_choices=False):
        """Ready for a new training: a free name, and the setup lists read again."""
        self.name_box.text = first_free_name(self.folder)
        old = {name: self.value(name) for name in self.choices} if keep_choices else {}
        stages = list(all_stages(self.stages_folder))
        self.choices = {
            "stage": (stages, stages.index("Gentle")),
            "steps": (STEP_CHOICES, STEP_CHOICES.index(1_000_000)),
            "start_from": ([None] + list_pilots(self.folder), 0),
            "keep": (["best", "last"], 0),
            "seed": (list(range(10)), 0),
        }
        for name, value in old.items():          # Keep what was chosen, where it still exists.
            values, _ = self.choices[name]
            if value in values:
                self.choices[name] = (values, values.index(value))

    def value(self, name):
        values, index = self.choices[name]
        return values[index]

    def change(self, name, direction):
        if self.job is not None:
            return                               # The setup is fixed once training starts.
        values, index = self.choices[name]
        self.choices[name] = (values, (index + direction) % len(values))

    def settings(self):
        """What the training job gets: train()'s arguments."""
        return dict(name=self.name_box.text, stage=all_stages(self.stages_folder)[self.value("stage")],
                    steps=self.value("steps"), seed=self.value("seed"), keep=self.value("keep"),
                    start_from=self.value("start_from"), envs=ENVS, processes=PROCESSES,
                    ppo=dict(PPO_SETTINGS), folder=self.folder)

    # --- Training -------------------------------------------------------------------------------

    def start(self):
        if self.job is not None:
            return
        problem = pilot_name_problem(self.name_box.text, self.folder)
        if problem:
            self.say(problem + ".", DANGER_COLOR)
            return
        self.job = self.make_job(**self.settings())
        self.job.start()
        self.clear_view()
        self.progress = TrainingProgress()
        self.stopping = False
        self.name_box.focused = False
        self.say("")

    def stop(self):
        if self.running():
            self.job.stop()
            self.stopping = True

    def running(self):
        return self.job is not None and not self.progress.finished

    def new_training(self):
        """After a training has ended: set up the next one."""
        if self.job is not None and self.progress.finished:
            self.job, self.progress = None, None
            self.clear_view()
            self.reset_setup(keep_choices=True)

    def prepare(self, start_from, stage_name):
        """Set up a training that continues `start_from` on a stage (TRAIN MORE, from the
        Pilots screen). Only between trainings."""
        if self.job is not None:
            return False
        self.reset_setup(keep_choices=True)
        for name, value in (("start_from", start_from), ("stage", stage_name)):
            values, _ = self.choices[name]
            if value in values:
                self.choices[name] = (values, values.index(value))
        return True

    def see_pilots(self):
        pilots = self.app.screens["pilots"]
        name = self.progress.saved["name"] if self.progress and self.progress.saved else None
        self.app.show("pilots")
        if name in pilots.names:
            pilots.list.select(pilots.names.index(name))
            pilots.pick_stages()

    def update(self):
        if self.job is not None and not self.progress.finished:
            self.progress.add_all(self.job.poll())
        if self.job is not None:
            self.update_view()

    # --- The viewport: the newest checkpoint, flying ---------------------------------------------

    def clear_view(self):
        self.view = None         # A Watcher flying the newest network loaded so far...
        self.view_steps = None   # ...the network's step count...
        self.wanted = None       # ...the newest one asked for...
        self.loading = False     # ...whether it's loading now...
        self.loaded = None       # ...(steps, pilot), once loaded, for update_view() to take...
        self.waiting = None      # ...or held until the current episode ends.
        self.view_problem = None

    def update_view(self):
        latest = self.progress.latest_test()
        if latest and latest["steps"] != self.wanted and not self.loading:
            self.load_in_background(latest["steps"])
        if self.loaded is not None:
            self.waiting, self.loaded = self.loaded, None
        if self.waiting is not None and (self.view is None or self.view.outcome is not None):
            # The first network flies at once; later ones take over between episodes.
            steps, pilot = self.waiting
            self.waiting = None
            if self.view is None:
                self.view = Watcher(pilot, self.job.settings["stage"])
                self.view.speed = VIEW_SPEED
            else:
                self.view.pilot = pilot          # Used from the next episode on...
                self.view.tally.clear()          # ...which is counted for it alone.
            self.view_steps = steps
        if self.view is not None:
            self.view.frame()

    def load_in_background(self, steps):
        """Load the network tested at `steps` in a thread: the window goes on meanwhile."""
        self.wanted, self.loading = steps, True
        path = checkpoint_path(self.job.settings["name"], steps, self.folder)

        def work():
            try:
                self.loaded = (steps, self.load_checkpoint(path, steps))
            except Exception as problem:     # Shown in the viewport, not a crash.
                self.view_problem = f"Can't load the network: {problem}"
            finally:
                self.loading = False

        threading.Thread(target=work, daemon=True).start()

    def close(self):
        """The game is closing. A training still running is stopped and given time to save
        the pilot so far, then its process is ended for sure."""
        if not self.running():
            return
        self.job.stop()
        deadline = time.monotonic() + CLOSE_WAIT
        while not self.progress.finished and time.monotonic() < deadline:
            self.progress.add_all(self.job.poll())
            time.sleep(0.05)
        self.job.terminate()

    def say(self, text, color=LABEL_COLOR):
        self.message, self.message_color = text, color

    # --- Keys and clicks -----------------------------------------------------------------------

    def handle(self, event):
        box = self.name_box
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if box.focused:
                    box.focused = False
                else:
                    self.app.show("home")        # Training goes on meanwhile.
            elif event.key == pygame.K_RETURN:
                self.start()
            elif self.job is None:
                box.handle(event)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            box.focused = self.job is None and box.rect.collidepoint(event.pos)
            action = hit(self.buttons, event.pos)
            if action:
                name, *arguments = action if isinstance(action, tuple) else (action,)
                getattr(self, name)(*arguments)

    # --- Drawing -------------------------------------------------------------------------------

    def draw(self, surface):
        fonts = self.app.fonts
        mouse = pygame.mouse.get_pos()
        surface.fill(SKY_COLOR)
        pygame.draw.rect(surface, GROUND_COLOR, (0, GROUND_Y, WIDTH, surface.get_height()))
        self.buttons = []
        self.draw_setup(surface, fonts, mouse)
        self.draw_status(surface, fonts, mouse)
        self.draw_learning(surface, fonts)
        self.draw_view(surface, fonts)
        draw_controls(surface, fonts, LAB_CONTROLS)

    def draw_setup(self, surface, fonts, mouse):
        panel(surface, MARGIN, MARGIN, PANEL_HEIGHT, SETUP_WIDTH)
        locked = self.job is not None
        header(surface, fonts, MARGIN, MARGIN + 4, "NEW PILOT", "SET" if locked else "",
               width=SETUP_WIDTH)
        left = MARGIN + PADDING
        label = fonts["label"].render("Name", True, LABEL_COLOR)
        surface.blit(label, label.get_rect(midleft=(left, self.name_box.rect.centery)))
        self.name_box.draw(surface, fonts)

        y = header(surface, fonts, MARGIN, 104, "TRAINING", width=SETUP_WIDTH) + 2
        start_from = self.value("start_from")
        rows = [("Stage", "stage", self.value("stage")),
                ("Steps", "steps", f"{self.value('steps'):,}"),
                ("Start from", "start_from", start_from or "a new network"),
                ("Keep", "keep", {"best": "the best test", "last": "the last"}[self.value("keep")]),
                ("Seed", "seed", str(self.value("seed")))]
        for label_text, name, shown in rows:
            middle = y + ROW / 2
            label = fonts["label"].render(label_text, True, LABEL_COLOR)
            surface.blit(label, label.get_rect(midleft=(left, middle)))
            less = pygame.Rect(left + 110, middle - 9, 18, 18)
            more = pygame.Rect(MARGIN + SETUP_WIDTH - PADDING - 18, middle - 9, 18, 18)
            for rect, direction in ((less, -1), (more, +1)):
                arrow_button(surface, rect, direction, mouse)
                self.buttons.append(Button(rect, ("change", name, direction), not locked))
            image = fonts["value"].render(shown, True, LABEL_COLOR if locked else VALUE_COLOR)
            surface.blit(image, image.get_rect(center=((less.right + more.left) / 2, middle)))
            y = y + ROW

        y = header(surface, fonts, MARGIN, y + 8, "HOW", width=SETUP_WIDTH)
        how = (f"{ENVS} rockets at once, each in its own process, learning in batches of "
               f"{PPO_SETTINGS['batch_size']} (see the step 23 experiments). A checkpoint is "
               "tested every 50,000 steps.")
        for line in wrap(how, fonts["label"], SETUP_WIDTH - 2 * PADDING):
            surface.blit(fonts["label"].render(line, True, LABEL_COLOR), (left, y + 2))
            y = y + 20

        bottom = MARGIN + PANEL_HEIGHT - PADDING
        start = pygame.Rect(left, bottom - BUTTON_HEIGHT, SETUP_WIDTH - 2 * PADDING,
                            BUTTON_HEIGHT)
        if not locked:
            small_button(surface, fonts, start, "START", mouse, GOOD_COLOR)
            self.buttons.append(Button(start, "start"))
        elif self.running():
            text = "STOPPING..." if self.stopping else "STOP"
            small_button(surface, fonts, start, text, mouse,
                         WARN_COLOR if self.stopping else DANGER_COLOR)
            self.buttons.append(Button(start, "stop", not self.stopping))
        else:
            half = (start.width - 8) / 2
            again = pygame.Rect(start.left, start.top, half, start.height)
            see = pygame.Rect(again.right + 8, start.top, half, start.height)
            small_button(surface, fonts, again, "NEW TRAINING", mouse, GOOD_COLOR)
            self.buttons.append(Button(again, "new_training"))
            can_see = self.progress.status == "saved"
            small_button(surface, fonts, see, "SEE IN PILOTS", mouse, enabled=can_see)
            self.buttons.append(Button(see, "see_pilots", can_see))
        if self.message:
            image = fonts["label"].render(self.message, True, self.message_color)
            surface.blit(image, image.get_rect(bottomleft=(left, start.top - 8)))

    def draw_status(self, surface, fonts, mouse):
        panel(surface, STATUS_LEFT, MARGIN, STATUS_HEIGHT, STATUS_WIDTH)
        left = STATUS_LEFT + PADDING
        width = STATUS_WIDTH - 2 * PADDING
        progress = self.progress
        if progress is None:
            header(surface, fonts, STATUS_LEFT, MARGIN + 4, "TRAINING LAB", width=STATUS_WIDTH)
            for i, line in enumerate((
                    "Set up a new pilot on the left, and press START.",
                    "Training runs in its own process: follow it here, or leave the Lab",
                    "and come back. STOP ends it early, and still saves the pilot so far.")):
                surface.blit(fonts["label"].render(line, True, LABEL_COLOR), (left, 48 + 22 * i))
            return
        status = {"waiting": "STARTING", "training": "STOPPING" if self.stopping else "LEARNING",
                  "saved": "SAVED", "failed": "FAILED"}[progress.status]
        y = header(surface, fonts, STATUS_LEFT, MARGIN + 4,
                   f"TRAINING {self.job.settings['name'].upper()}", status, width=STATUS_WIDTH)
        if progress.status == "waiting":
            text = "Starting the training process. Loading PyTorch takes a moment..."
            surface.blit(fonts["label"].render(text, True, LABEL_COLOR), (left, y + 6))
            return
        if progress.status == "failed":
            surface.blit(fonts["label"].render("Training failed:", True, DANGER_COLOR),
                         (left, y + 6))
            surface.blit(fonts["value"].render(progress.error[:90], True, DANGER_COLOR),
                         (left, y + 30))
            return

        # The progress bar, then the numbers under it.
        bar = pygame.Rect(left, y + 8, width, 10)
        pygame.draw.rect(surface, TRACK_COLOR, bar, border_radius=5)
        if progress.fraction() > 0:
            pygame.draw.rect(surface, GOOD_COLOR,
                             (bar.x, bar.y, max(10, bar.width * progress.fraction()), bar.height),
                             border_radius=5)
        y = bar.bottom + 10
        left_time = progress.time_left()
        best, latest = progress.best_test(), progress.latest_test()
        rows = [
            ("Steps", f"{progress.steps:,} of {progress.goal:,}  ({progress.fraction():.0%})"),
            ("Episodes flown", f"{progress.episodes:,}"),
            ("Time", duration_text(progress.seconds)
             + (f"   ·   about {duration_text(left_time)} left" if left_time is not None else "")),
            ("Latest test", f"{latest['landed']:.0%} landed at {steps_text(latest['steps'])}"
             if latest else "none yet"),
            ("Best test", f"{best['landed']:.0%} landed at {steps_text(best['steps'])}"
             if best else "none yet"),
        ]
        if progress.status == "saved":
            saved = progress.saved
            ending = "stopped early" if saved["stopped_early"] else "done"
            rows[2] = ("Time", f"{duration_text(saved['seconds'])}   ·   {ending}")
            rows.append(("Saved", f"{saved['name']}, keeping the network from "
                                  f"{saved['kept']:,} steps"))
        for label, value in rows:
            surface.blit(fonts["label"].render(label, True, LABEL_COLOR), (left, y))
            surface.blit(fonts["value"].render(value, True, VALUE_COLOR), (left + 150, y + 1))
            y = y + 22

    def draw_learning(self, surface, fonts):
        """Below the status: the landed rate and the reward over the whole training (so the
        charts fill up from left to right as it goes), and the outcome strip."""
        panel(surface, STATUS_LEFT, LEARN_TOP, LEARN_HEIGHT, CHARTS_WIDTH)
        progress = self.progress
        left, width = STATUS_LEFT + PADDING, CHARTS_WIDTH - 2 * PADDING
        if progress is None or progress.goal is None:
            start, goal = 0, self.value("steps") if progress is None else 1
        else:
            start, goal = progress.start_steps, progress.goal

        y = header(surface, fonts, STATUS_LEFT, LEARN_TOP + 4, "LANDED",
                   "line: training, latest 100 episodes  ·  dots: checkpoint tests",
                   width=CHARTS_WIDTH)
        landed = [Series(progress.landed_curve if progress else [], TRAINING_LINE_COLOR),
                  Series([(test["steps"], test["landed"]) for test in progress.tests]
                         if progress else [], TEST_LINE_COLOR)]
        draw_chart(surface, fonts, pygame.Rect(left, y + 2, width, 130), landed,
                   Axes(start, goal, 0, 1, [0, 0.5, 1]), y_text=lambda v: f"{v:.0%}")

        y = header(surface, fonts, STATUS_LEFT, y + 140, "REWARD",
                   "average, latest 100 episodes", width=CHARTS_WIDTH)
        points = progress.reward_curve if progress else []
        low, high, ticks = value_axis([value for _, value in points], fallback=(-300, 200))
        draw_chart(surface, fonts, pygame.Rect(left, y + 2, width, 110),
                   [Series(points, REWARD_LINE_COLOR)], Axes(start, goal, low, high, ticks),
                   y_text=lambda v: f"{v:+.0f}")

        outcomes = list(progress.strip) if progress else []
        rate = (f"{outcomes.count('landed') / len(outcomes):.0%} LANDED" if outcomes
                else "NONE YET")
        y = header(surface, fonts, STATUS_LEFT, y + 120, f"LATEST {STRIP} EPISODES", rate,
                   width=CHARTS_WIDTH)
        strip = pygame.Rect(left, y + 4, width, 22)
        pygame.draw.rect(surface, TRACK_COLOR, strip)
        for rect, color in strip_bars(outcomes, strip):
            pygame.draw.rect(surface, color, rect)
        x = left
        for outcome, color in OUTCOME_COLORS.items():           # The key to the colors.
            pygame.draw.rect(surface, color, (x, strip.bottom + 9, 10, 10), border_radius=2)
            label = fonts["header"].render(outcome.replace("_", " "), True, LABEL_COLOR)
            surface.blit(label, (x + 14, strip.bottom + 6))
            x = x + 14 + label.get_width() + 16

    def draw_view(self, surface, fonts):
        """Right of the charts: the newest checkpoint, flying the training's stage."""
        panel(surface, VIEW_LEFT, LEARN_TOP, LEARN_HEIGHT, VIEW_WIDTH)
        view = self.view
        header(surface, fonts, VIEW_LEFT, LEARN_TOP + 4, "NEWEST CHECKPOINT",
               f"{VIEW_SPEED}x SPEED" if view else "", width=VIEW_WIDTH)
        left, width = VIEW_LEFT + PADDING, VIEW_WIDTH - 2 * PADDING
        screen = pygame.Rect(left, LEARN_TOP + 32, width, VIEW_HEIGHT)
        pygame.draw.rect(surface, TRACK_COLOR, screen)
        if view is None:
            if self.view_problem:
                text, color = self.view_problem, DANGER_COLOR
            elif self.loading:
                text, color = "Loading the newest network...", LABEL_COLOR
            else:
                text, color = ("Each checkpoint (every 50,000 steps) flies here once it has "
                               "been tested: you see the pilot learn."), LABEL_COLOR
            for i, line in enumerate(wrap(text, fonts["label"], width - 16)):
                image = fonts["label"].render(line, True, color)
                surface.blit(image, (screen.x + 8, screen.y + 8 + 20 * i))
            return
        # The whole scene drawn at full size, off screen, then scaled into the viewport.
        if self.view_picture is None:
            self.view_picture = pygame.Surface((WIDTH, HEIGHT))
        self.view_camera.follow(view.rocket)
        draw_scene(self.view_picture, self.view_camera, view.rocket, view.explosion, None, 0)
        surface.blit(pygame.transform.smoothscale(self.view_picture, screen.size), screen)
        if view.outcome is not None:
            image = fonts["value"].render(view.outcome.replace("_", " ").upper(), True,
                                          OUTCOME_COLORS[view.outcome])
            surface.blit(image, image.get_rect(midtop=(screen.centerx, screen.y + 6)))

        test = next((t for t in self.progress.tests if t["steps"] == self.view_steps), None)
        tally = view.tally
        rows = [("Network", f"from {self.view_steps:,} steps"),
                ("Its test", f"{test['landed']:.0%} landed" if test else "-"),
                ("Stage", self.job.settings["stage"].name),
                ("Watched", f"{sum(tally.values())} episodes"),
                ("  landed", f"{tally['landed']}"),
                ("  off pad", f"{tally['off_pad']}"),
                ("  crashed", f"{tally['crashed'] + tally['out_of_bounds']}")]
        y = screen.bottom + 12
        for label, value in rows:
            surface.blit(fonts["label"].render(label, True, LABEL_COLOR), (left, y))
            image = fonts["value"].render(value, True, VALUE_COLOR)
            surface.blit(image, image.get_rect(topright=(left + width, y + 1)))
            y = y + 22
        if self.waiting is not None:
            note = f"Next: the network from {self.waiting[0]:,} steps, after this episode."
            for line in wrap(note, fonts["header"], width):
                surface.blit(fonts["header"].render(line, True, LABEL_COLOR), (left, y + 4))
                y = y + 16
