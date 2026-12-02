"""The Pilots screen: every trained pilot, and what its manifest says about it.

On the left, the list of saved pilots. On the right, the chosen one: how it was trained
(its stages, steps, settings), and a chart of its checkpoint tests, with the network that
was kept marked. On the stage chosen at the bottom (its own one to begin with), WATCH
shows it flying, and EVALUATE gives it a fair test: 100 episodes, the same starts as
`evaluate.py --seed 0`, flown a few milliseconds per frame so the window stays smooth.
DELETE removes a pilot for good, so it takes a second press.

Only manifests are read here, which is quick: the networks themselves (and PyTorch) are
loaded only when a pilot flies.
"""

from datetime import datetime

import pygame

from charts import Axes, Marker, Series, draw_chart, steps_text
from evaluate import OUTCOMES, Evaluation, make_pilot
from hud import (
    CRASHED_COLOR, DANGER_COLOR, GOOD_COLOR, LABEL_COLOR, LANDED_COLOR, MARGIN, OFF_PAD_COLOR,
    PADDING, PILOTS_CONTROLS, TRACK_COLOR, VALUE_COLOR, draw_controls, header, panel,
)
from pilot_store import PILOTS_FOLDER, delete_pilot, lessons, list_pilots, load_manifest
from stage_store import STAGES_FOLDER, all_stages
from stages import Stage
from scene import GROUND_COLOR, GROUND_Y, SKY_COLOR, WIDTH
from screens import Screen
from ui_kit import Button, ListView, arrow_button, hit, small_button

LIST_WIDTH = 300
DETAIL_LEFT = MARGIN + LIST_WIDTH + MARGIN
DETAIL_WIDTH = WIDTH - MARGIN - DETAIL_LEFT
PANEL_HEIGHT = GROUND_Y - 12 - MARGIN
ROW_HEIGHT = 24
BUTTON_HEIGHT = 30
CRASHED_LINE_COLOR = (200, 90, 80)
TEST_EPISODES = 100          # EVALUATE: as many episodes as evaluate.py flies by default...
TEST_SEED = 0                # ...from the same seed, so the results match it.
FRAME_BUDGET = 0.012         # Seconds of testing per frame: the rest is left for drawing.
TEST_LEFT = DETAIL_LEFT + 520                 # The test box, right of the details.
TEST_WIDTH = DETAIL_LEFT + DETAIL_WIDTH - PADDING - TEST_LEFT
OUTCOME_COLORS = {"landed": LANDED_COLOR, "off_pad": OFF_PAD_COLOR, "crashed": CRASHED_COLOR}


def best_test(manifest):
    """The checkpoint test with the most landings (then the highest reward), or None."""
    tests = manifest.get("tests") or []
    return max(tests, key=lambda test: (test["landed"], test["reward"])) if tests else None


def list_detail(manifest):
    """The short line under a pilot's name in the list."""
    best = best_test(manifest)
    tested = f"best {best['landed']:.0%}" if best else "not tested"
    return f"{manifest['stage']['name']} · {steps_text(manifest['steps'])} steps · {tested}"


def pilot_rows(manifest):
    """What the details panel shows, as (label, value) rows. Pilots saved by older versions
    of train.py lack some fields, so each one has a fallback."""
    kept = manifest.get("kept", manifest["steps"])
    best = best_test(manifest)
    ppo = manifest.get("ppo") or {}
    rockets = f"{manifest['parallel_rockets']} at once"
    if manifest.get("processes"):
        rockets = rockets + ", in separate processes"
    created = datetime.fromisoformat(manifest["created"]).strftime("%Y-%m-%d %H:%M")
    return [
        ("Trained on", " → ".join(f"{lesson['stage']} to {steps_text(lesson['steps'])}"
                                  for lesson in lessons(manifest))),
        ("Steps", f"{manifest['steps']:,}"),
        ("Kept network", f"{kept:,} steps" + (" (its best test)" if kept != manifest["steps"]
                                             else " (the last one)")),
        ("Best test", f"{best['landed']:.0%} landed at {steps_text(best['steps'])}"
         if best else "not tested"),
        ("Started from", manifest.get("start_from") or "a new network"),
        ("Training time", f"{manifest['training_seconds'] / 60:.1f} min"),
        ("Rockets", rockets),
        ("Batch size", f"{ppo.get('batch_size', 64)}"),
        ("Seed", f"{manifest['seed']}"),
        ("Saved", created),
    ]


def checkpoint_series(manifest):
    """The chart's lines: landed and crashed, per checkpoint test, as fractions 0 to 1."""
    tests = manifest.get("tests") or []
    return [Series([(t["steps"], t["landed"]) for t in tests], GOOD_COLOR, "landed"),
            Series([(t["steps"], t["crashed"]) for t in tests], CRASHED_LINE_COLOR, "crashed")]


class PilotsScreen(Screen):

    def __init__(self, app, folder=PILOTS_FOLDER, stages_folder=STAGES_FOLDER):
        super().__init__(app)
        self.folder = folder
        self.stages_folder = stages_folder
        self.stages = []         # (name, Stage) pairs WATCH can fly the chosen pilot on...
        self.stage_index = 0     # ...and which one, moved with the arrows.
        self.list = ListView((MARGIN + PADDING, 46, LIST_WIDTH - 2 * PADDING, 528))
        self.names = []
        self.manifests = {}      # Name -> manifest, or the reason it can't be read.
        self.pending = None      # ("delete", name) after the first press.
        self.message, self.message_color = "", LABEL_COLOR
        self.buttons = []
        self.reports = {}        # (pilot, stage name) -> the Report of its last test.
        self.testing = None      # (pilot, stage name) of the test running now...
        self.evaluation = None   # ...and the test itself, once its pilot has loaded.
        self.loading_shown = False   # "Loading..." has been drawn: now the pilot may load.

    # --- The list ------------------------------------------------------------------------------

    def enter(self):
        self.refresh(keep=self.selected())

    def refresh(self, keep=None):
        """Read the pilots again: training or deleting changes them."""
        self.names = list_pilots(self.folder)
        self.manifests = {}
        items = []
        for name in self.names:
            try:
                manifest = load_manifest(name, self.folder)
                self.manifests[name] = manifest
                items.append((name, list_detail(manifest)))
            except (ValueError, KeyError) as problem:      # An old or damaged manifest.
                self.manifests[name] = f"Can't read its manifest: {problem}"
                items.append((name, "can't be read"))
        self.list.set_items(items)
        if keep in self.names:
            self.list.select(self.names.index(keep))
        self.pending = None
        self.pick_stages()

    def pick_stages(self):
        """The stages to watch the chosen pilot on: every stage, starting at its own. A
        pilot trained on a stage that's since been deleted still has it in its manifest."""
        self.stages = list(all_stages(self.stages_folder).items())
        manifest = self.manifests.get(self.selected())
        self.stage_index = 0
        if isinstance(manifest, dict):
            own = manifest["stage"]["name"]
            names = [name for name, _ in self.stages]
            if own not in names:
                self.stages.insert(0, (own, Stage.from_dict(manifest["stage"])))
                names.insert(0, own)
            self.stage_index = names.index(own)

    def change_stage(self, direction):
        self.stage_index = (self.stage_index + direction) % len(self.stages)

    def can_watch(self):
        return isinstance(self.manifests.get(self.selected()), dict)

    def watch(self):
        if self.can_watch():
            _, stage = self.stages[self.stage_index]
            self.app.screens["watch"].watch(self.selected(), stage, self.folder)

    def selected(self):
        return None if self.list.selected is None else self.names[self.list.selected]

    def stage_name(self):
        return self.stages[self.stage_index][0] if self.stages else None

    # --- Testing --------------------------------------------------------------------------------

    def evaluate(self):
        """Start a fair test of the chosen pilot on the chosen stage. One test at a time."""
        if not self.can_watch() or self.testing:
            return
        self.testing = (self.selected(), self.stage_name())
        self.evaluation = None
        self.loading_shown = False
        self.say("")

    def update(self):
        if self.testing and self.evaluation is None:
            if not self.loading_shown:
                return               # Draw "Loading..." first: loading takes a moment.
            name, stage_name = self.testing
            stage = dict(self.stages)[stage_name]
            try:
                pilot = make_pilot(name, self.folder)
            except (FileNotFoundError, ValueError) as problem:
                self.testing = None
                self.say(f"Can't load {name!r}: {problem}", DANGER_COLOR)
                return
            self.evaluation = Evaluation(pilot, stage, TEST_EPISODES, TEST_SEED)
        elif self.evaluation is not None:
            if self.evaluation.advance(FRAME_BUDGET):
                self.reports[self.testing] = self.evaluation.report()
                self.testing, self.evaluation = None, None

    def train_more(self):
        """Open the Training Lab, set up to continue this pilot on the chosen stage."""
        if not self.can_watch():
            return
        lab = self.app.screens["lab"]
        if lab.job is not None and not lab.progress.finished:
            self.say("The Training Lab is busy with another training.", DANGER_COLOR)
            return
        if lab.job is not None:
            lab.new_training()                   # The last one has ended: clear it away.
        self.app.show("lab")
        lab.prepare(self.selected(), self.stage_name())

    # --- Deleting -------------------------------------------------------------------------------

    def delete(self):
        """Delete the chosen pilot, network and checkpoints. It takes a second press."""
        name = self.selected()
        if name is None:
            return
        if self.pending != ("delete", name):
            self.pending = ("delete", name)
            self.say(f"Press DELETE again to delete {name!r}, with all its checkpoints.",
                     DANGER_COLOR)
            return
        index = self.names.index(name)
        if self.testing and self.testing[0] == name:
            self.testing, self.evaluation = None, None      # Stop testing it first.
        self.reports = {key: report for key, report in self.reports.items() if key[0] != name}
        delete_pilot(name, self.folder)
        remaining = [other for other in self.names if other != name]
        self.refresh(keep=remaining[min(index, len(remaining) - 1)] if remaining else None)
        self.say(f"Deleted {name!r}.")

    def say(self, text, color=LABEL_COLOR):
        self.message, self.message_color = text, color

    # --- Keys and clicks -----------------------------------------------------------------------

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.app.show("home")
                return
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                self.change_stage(-1 if event.key == pygame.K_LEFT else +1)
                return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            action = hit(self.buttons, event.pos)
            if action:
                # An action is a method's name, maybe with what to pass it:
                # "delete", or ("change_stage", -1).
                name, *arguments = action if isinstance(action, tuple) else (action,)
                getattr(self, name)(*arguments)
                return
        before = self.list.selected
        if self.list.handle(event) == "activate":
            self.watch()                    # Enter, or a second click on the same pilot.
        elif self.list.selected != before:
            self.pending = None             # Another pilot: DELETE starts over...
            self.say("")
            self.pick_stages()              # ...and WATCH starts at its own stage.

    # --- Drawing -------------------------------------------------------------------------------

    def draw(self, surface):
        fonts = self.app.fonts
        mouse = pygame.mouse.get_pos()
        # Plain sky and ground behind the panels: a rocket there would show through.
        surface.fill(SKY_COLOR)
        pygame.draw.rect(surface, GROUND_COLOR, (0, GROUND_Y, WIDTH, surface.get_height()))
        self.buttons = []

        panel(surface, MARGIN, MARGIN, PANEL_HEIGHT, LIST_WIDTH)
        header(surface, fonts, MARGIN, MARGIN + 4, "PILOTS", f"{len(self.names)}",
               width=LIST_WIDTH)
        self.list.draw(surface, fonts, mouse)
        panel(surface, DETAIL_LEFT, MARGIN, PANEL_HEIGHT, DETAIL_WIDTH)
        name = self.selected()
        if name is None:
            self.draw_empty(surface, fonts)
        elif isinstance(self.manifests[name], str):
            header(surface, fonts, DETAIL_LEFT, MARGIN + 4, name.upper(), width=DETAIL_WIDTH)
            self.text(surface, fonts, self.manifests[name], DANGER_COLOR, 60)
        else:
            self.draw_details(surface, fonts, name, self.manifests[name])
            self.draw_test(surface, fonts, name)
        self.draw_buttons(surface, fonts, mouse)
        draw_controls(surface, fonts, PILOTS_CONTROLS)

    def text(self, surface, fonts, line, color, y):
        image = fonts["label"].render(line, True, color)
        surface.blit(image, (DETAIL_LEFT + PADDING, y))

    def draw_empty(self, surface, fonts):
        header(surface, fonts, DETAIL_LEFT, MARGIN + 4, "NO PILOTS YET", width=DETAIL_WIDTH)
        self.text(surface, fonts, "Trained pilots appear here. Train one with train.py, or in "
                  "the Training Lab once it's built (step 30).", LABEL_COLOR, 50)

    def draw_details(self, surface, fonts, name, manifest):
        header(surface, fonts, DETAIL_LEFT, MARGIN + 4, name.upper(),
               manifest["stage"]["name"].upper(), width=DETAIL_WIDTH)
        left, y = DETAIL_LEFT + PADDING, 46
        for label, value in pilot_rows(manifest):
            surface.blit(fonts["label"].render(label, True, LABEL_COLOR), (left, y))
            surface.blit(fonts["value"].render(value, True, VALUE_COLOR), (left + 140, y + 1))
            y = y + ROW_HEIGHT

        y = header(surface, fonts, DETAIL_LEFT, y + 8, "CHECKPOINT TESTS",
                   "landed · crashed, on the same fixed starts", width=DETAIL_WIDTH)
        series = checkpoint_series(manifest)
        low, high = (min(x for x, _ in series[0].points),
                     max(x for x, _ in series[0].points)) if series[0].points else (0, 1)
        axes = Axes(low, high, 0, 1, [0, 0.5, 1])
        markers = [Marker(manifest["kept"], VALUE_COLOR, "kept")] if "kept" in manifest else []
        chart = pygame.Rect(left, y + 6, DETAIL_WIDTH - 2 * PADDING, 220)
        draw_chart(surface, fonts, chart, series, axes, y_text=lambda v: f"{v:.0%}",
                   markers=markers)

    def draw_test(self, surface, fonts, name):
        """The test box, right of the details: the test of this pilot on the chosen stage,
        running or done, or how to start one."""
        stage_name = self.stage_name()
        key = (name, stage_name)
        y = header(surface, fonts, TEST_LEFT - PADDING, 42, f"TEST ON {stage_name.upper()}",
                   f"{TEST_EPISODES} EPISODES, SEED {TEST_SEED}", width=TEST_WIDTH + 2 * PADDING)
        x = TEST_LEFT
        if self.testing == key:
            if self.evaluation is None:
                self.loading_shown = True
                self.line(surface, fonts, "Loading the pilot and its network...", x, y + 6)
                return
            done = len(self.evaluation.results)
            self.line(surface, fonts, f"Flying: {done} of {TEST_EPISODES} episodes", x, y + 6)
            self.bar(surface, x, y + 34, TEST_WIDTH, self.evaluation.progress, GOOD_COLOR)
            return
        report = self.reports.get(key)
        if report is None:
            self.line(surface, fonts, "Not tested here yet. EVALUATE flies the same", x, y + 6)
            self.line(surface, fonts, "starts as evaluate.py, for a fair comparison.", x, y + 28)
            return
        for outcome in OUTCOMES:
            rate = report.rate(outcome)
            color = OUTCOME_COLORS.get(outcome, LABEL_COLOR)
            self.line(surface, fonts, outcome.replace("_", " "), x, y + 4)
            self.bar(surface, x + 110, y + 11, TEST_WIDTH - 110 - 60, rate, color)
            value = fonts["value"].render(f"{rate:.0%}", True, VALUE_COLOR if rate else LABEL_COLOR)
            surface.blit(value, value.get_rect(topright=(x + TEST_WIDTH, y + 4)))
            y = y + 24
        landings = report.landings()
        reward = report.mean(result.reward for result in report.results)
        averages = [("Average reward", f"{reward:+.1f}")]
        if landings:
            touchdown = report.mean(result.touchdown_speed for result in landings)
            fuel = report.mean(result.fuel_used for result in landings)
            averages += [("Landings: touchdown", f"{touchdown:.1f} m/s"),
                         ("Landings: fuel used", f"{fuel:.1f} kg")]
        for label, value in averages:
            self.line(surface, fonts, label, x, y + 4)
            image = fonts["value"].render(value, True, VALUE_COLOR)
            surface.blit(image, image.get_rect(topright=(x + TEST_WIDTH, y + 5)))
            y = y + 24

    def line(self, surface, fonts, text, x, y):
        surface.blit(fonts["label"].render(text, True, LABEL_COLOR), (x, y))

    def bar(self, surface, x, y, width, fraction, color):
        pygame.draw.rect(surface, TRACK_COLOR, (x, y, width, 8), border_radius=4)
        if fraction > 0:
            pygame.draw.rect(surface, color, (x, y, max(8, width * fraction), 8),
                             border_radius=4)

    def draw_buttons(self, surface, fonts, mouse):
        bottom = MARGIN + PANEL_HEIGHT - PADDING
        delete = pygame.Rect(DETAIL_LEFT + DETAIL_WIDTH - PADDING - 110,
                             bottom - BUTTON_HEIGHT - 4, 110, BUTTON_HEIGHT + 4)
        armed = self.pending is not None
        enabled = self.selected() is not None
        small_button(surface, fonts, delete, "DELETE", mouse,
                     DANGER_COLOR if armed else None, enabled)
        self.buttons.append(Button(delete, "delete", enabled))
        train_more = delete.move(-(110 + 8), 0)
        small_button(surface, fonts, train_more, "TRAIN MORE", mouse, enabled=self.can_watch())
        self.buttons.append(Button(train_more, "train_more", self.can_watch()))
        # Stage, then the stage between two arrows, then what to do there.
        left, middle = DETAIL_LEFT + PADDING, delete.centery
        can_watch = self.can_watch()
        label = fonts["label"].render("Stage", True, LABEL_COLOR)
        surface.blit(label, label.get_rect(midleft=(left, middle)))
        less = pygame.Rect(left + 50, middle - 9, 18, 18)
        more = less.move(18 + 170, 0)
        for rect, direction in ((less, -1), (more, +1)):
            arrow_button(surface, rect, direction, mouse)
            self.buttons.append(Button(rect, ("change_stage", direction), can_watch))
        if self.stages:
            name = self.stages[self.stage_index][0]
            manifest = self.manifests.get(self.selected())
            if isinstance(manifest, dict) and name == manifest["stage"]["name"]:
                name = name + " (its own)"
            image = fonts["value"].render(name, True, VALUE_COLOR)
            surface.blit(image, image.get_rect(center=((less.right + more.left) / 2, middle)))
        watch = pygame.Rect(more.right + 12, delete.top, 110, delete.height)
        small_button(surface, fonts, watch, "WATCH", mouse, GOOD_COLOR if can_watch else None,
                     can_watch)
        self.buttons.append(Button(watch, "watch", can_watch))
        test = watch.move(110 + 8, 0)
        can_test = can_watch and self.testing is None
        small_button(surface, fonts, test, "EVALUATE", mouse, enabled=can_test)
        self.buttons.append(Button(test, "evaluate", can_test))
        if self.message:
            image = fonts["label"].render(self.message, True, self.message_color)
            surface.blit(image, image.get_rect(bottomleft=(left, delete.top - 8)))
