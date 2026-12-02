"""The Pilots screen: every trained pilot, and what its manifest says about it.

On the left, the list of saved pilots. On the right, the chosen one: how it was trained
(its stages, steps, settings), and a chart of its checkpoint tests, with the network that
was kept marked. WATCH shows it flying, on any stage (its own one to begin with). DELETE
removes a pilot for good, so it takes a second press.

Only manifests are read here, which is quick: the networks themselves (and PyTorch) are
loaded only when a pilot flies.
"""

from datetime import datetime

import pygame

from charts import Axes, Marker, Series, draw_chart, steps_text
from hud import (
    DANGER_COLOR, GOOD_COLOR, LABEL_COLOR, MARGIN, PADDING, PILOTS_CONTROLS, VALUE_COLOR,
    draw_controls, header, panel,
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

    def draw_buttons(self, surface, fonts, mouse):
        bottom = MARGIN + PANEL_HEIGHT - PADDING
        delete = pygame.Rect(DETAIL_LEFT + DETAIL_WIDTH - PADDING - 120,
                             bottom - BUTTON_HEIGHT - 4, 120, BUTTON_HEIGHT + 4)
        armed = self.pending is not None
        enabled = self.selected() is not None
        small_button(surface, fonts, delete, "DELETE", mouse,
                     DANGER_COLOR if armed else None, enabled)
        self.buttons.append(Button(delete, "delete", enabled))
        # Watch it fly on, then the stage between two arrows, then the button.
        left, middle = DETAIL_LEFT + PADDING, delete.centery
        can_watch = self.can_watch()
        label = fonts["label"].render("Watch it fly on", True, LABEL_COLOR)
        surface.blit(label, label.get_rect(midleft=(left, middle)))
        less = pygame.Rect(left + 120, middle - 9, 18, 18)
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
        watch = pygame.Rect(more.right + 12, delete.top, 120, delete.height)
        small_button(surface, fonts, watch, "WATCH", mouse, GOOD_COLOR if can_watch else None,
                     can_watch)
        self.buttons.append(Button(watch, "watch", can_watch))
        if self.message:
            image = fonts["label"].render(self.message, True, self.message_color)
            surface.blit(image, image.get_rect(bottomleft=(left, delete.top - 8)))
