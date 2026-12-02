"""The Stages screen: look at every stage, and make, change, save and delete your own.

On the left, the list of stages (the built-in ones, then yours). In the middle, the chosen
one: its name, and one editor per start setting (default, fixed or a range). On the right,
a preview of where its flights start (preview.py), redrawn as the settings change.
Built-in stages can be looked at but not changed: COPY makes one of your own from them.

Nothing is lost by accident: leaving unsaved changes, or deleting a stage, needs a second
press. The rules live in methods (choose, save, delete, ...) that tests call directly.
"""

import pygame

from fields import FIELDS
from hud import (
    DANGER_COLOR, GOOD_COLOR, LABEL_COLOR, MARGIN, PADDING, STAGES_CONTROLS, WARN_COLOR,
    draw_controls, header, panel,
)
from physics import Rocket
from preview import (
    DRIFT_SECONDS, PREVIEW_STARTS, WORLD_TOP, PreviewMap, draw_text_lines, preview_starts,
)
from scene import GROUND_Y, WIDTH, Camera, draw_scene
from screens import Screen
from stage_store import (
    STAGES_FOLDER, check_stage_name, delete_stage, find_stage, save_stage, stage_names,
)
from stages import BUILTIN_STAGES, Stage
from ui_kit import NAME_CHARACTERS, Button, ListView, TextInput, ValueEditor, hit, small_button

LIST_WIDTH = 300             # The left panel.
EDIT_LEFT = MARGIN + LIST_WIDTH + MARGIN
EDIT_WIDTH = 620             # The right panel.
PREVIEW_LEFT = EDIT_LEFT + EDIT_WIDTH + MARGIN     # The preview, right of both panels.
PREVIEW_WIDTH = WIDTH - MARGIN - PREVIEW_LEFT
PANEL_HEIGHT = GROUND_Y - 12 - MARGIN
EDITOR_ROW = 40              # Pixels per setting.
BUTTON_HEIGHT = 30
BUILTIN_HINT = "A built-in stage: look only. COPY it to make your own."


def name_problem(text):
    """What's wrong with a stage name, or None."""
    try:
        check_stage_name(text)
    except ValueError as problem:
        return str(problem).split(":")[0]       # The short part, before the details.
    return None


def describe(stage):
    """A short line about a stage, for the list: how many settings it changes, and how
    many of those are random ranges."""
    if not stage.values:
        return "the default start"
    ranges = sum(isinstance(value, (tuple, list)) for value in stage.values.values())
    return f"{len(stage.values)} settings, {ranges} random"


class StageDraft:
    """The stage being looked at or edited: a name box and one ValueEditor per setting.

    saved_name: the file it was loaded from (None for a new stage, or a built-in one).
    builtin: True for a built-in stage, which can't be changed.
    """

    def __init__(self, stage, builtin=False, saved_name=None, rect=None):
        self.builtin = builtin
        self.saved_name = saved_name
        # A built-in stage's name can't change, so there's nothing to check.
        self.name_box = TextInput(rect or (0, 0, 260, 30), stage.name,
                                  allowed=NAME_CHARACTERS,
                                  check=None if builtin else name_problem)
        self.editors = [ValueEditor(field, stage.values.get(field.name)) for field in FIELDS]
        self.original = self.snapshot()

    @property
    def name(self):
        return self.name_box.text

    def values(self):
        """The settings that aren't left at their default, as a Stage keeps them."""
        return {editor.field.name: editor.value for editor in self.editors
                if editor.value is not None}

    def stage(self):
        return Stage(self.name, self.values())

    def snapshot(self):
        return self.name, self.values()

    def changed(self):
        """Is there anything to save? A new stage always has: it isn't saved anywhere yet."""
        return self.saved_name is None or self.snapshot() != self.original


class StagesScreen(Screen):

    def __init__(self, app, folder=STAGES_FOLDER):
        super().__init__(app)
        self.folder = folder
        self.list = ListView((MARGIN + PADDING, 46, LIST_WIDTH - 2 * PADDING, 480))
        self.names = []          # The stage names, in the list's order.
        self.draft = None
        self.message, self.message_color = "", LABEL_COLOR
        self.pending = None      # An action waiting for its second press: ("leave", ...).
        self.buttons = []
        self.camera = Camera()
        self.rocket = Rocket()   # For the sky behind the panels.
        self.sample_seed = 0     # NEW SAMPLES moves it on, for a different dozen starts.
        self.preview_key = None  # What the starts below were drawn for.
        self.starts = []

    # --- The list ------------------------------------------------------------------------------

    def enter(self):
        self.pending = None
        self.refresh(keep=self.draft.name if self.draft else "Gentle")

    def refresh(self, keep=None):
        """Read the stages again (after a save or delete), and load `keep` if it's there."""
        self.names = stage_names(self.folder)
        items = []
        for name in self.names:
            kind = "built-in" if name in BUILTIN_STAGES else "yours"
            items.append((name, f"{kind} · {describe(find_stage(name, self.folder))}"))
        self.list.set_items(items)
        index = self.names.index(keep) if keep in self.names else 0
        self.list.select(index)
        self.load(self.names[index])

    def load(self, name):
        builtin = name in BUILTIN_STAGES
        self.draft = StageDraft(find_stage(name, self.folder), builtin,
                                None if builtin else name, self.name_rect())
        self.pending = None
        self.say(BUILTIN_HINT if builtin else "")

    def choose(self, index):
        """Pick another stage in the list. With unsaved changes, it takes a second press."""
        if index == self.list.selected and not self.pending:
            return
        if self.draft.changed() and not self.draft.builtin and self.pending != ("leave", index):
            self.pending = ("leave", index)
            self.say("Unsaved changes: SAVE them, or choose again to drop them.", WARN_COLOR)
            return
        self.list.select(index)
        self.load(self.names[index])

    # --- Making, saving and deleting -----------------------------------------------------------

    def unique_name(self, base):
        """base, or base-2, base-3, ... : the first name no stage has yet."""
        taken = set(stage_names(self.folder))
        name, number = base, 2
        while name in taken:
            name, number = f"{base}-{number}", number + 1
        return name

    def new(self, values=None, base="my-stage"):
        """Start a new, unsaved stage (with these values, for a copy)."""
        stage = Stage(self.unique_name(base), dict(values or {}))
        self.draft = StageDraft(stage, rect=self.name_rect())
        self.draft.name_box.focused = True           # Ready to type its name.
        self.pending = None
        self.say("A new stage: give it a name and settings, then SAVE.")

    def copy(self):
        self.new(self.draft.values(), base=f"{self.draft.name}-copy")

    def save(self):
        """Save the draft. Returns True if it was saved."""
        draft = self.draft
        if draft.builtin:
            self.say(BUILTIN_HINT, WARN_COLOR)
            return False
        problem = name_problem(draft.name)
        if problem:
            self.say(problem + ".", DANGER_COLOR)
            return False
        if draft.name != draft.saved_name and draft.name in self.names:
            self.say(f"There's already a stage called {draft.name!r}.", DANGER_COLOR)
            return False
        save_stage(draft.stage(), self.folder, overwrite=draft.name == draft.saved_name)
        if draft.saved_name and draft.saved_name != draft.name:
            delete_stage(draft.saved_name, self.folder)    # Saved under a new name: a move.
        self.refresh(keep=draft.name)
        self.say(f"Saved {draft.name!r}.", GOOD_COLOR)
        return True

    def delete(self):
        """Delete the chosen saved stage. It takes a second press."""
        name = self.draft.saved_name
        if self.draft.builtin or name is None:
            return
        if self.pending != ("delete", name):
            self.pending = ("delete", name)
            self.say(f"Press DELETE again to delete {name!r} for good.", DANGER_COLOR)
            return
        delete_stage(name, self.folder)
        index = self.names.index(name)
        self.names.remove(name)
        self.refresh(keep=self.names[min(index, len(self.names) - 1)])
        self.say(f"Deleted {name!r}.", LABEL_COLOR)

    def leave(self):
        """Back to Home. With unsaved changes, it takes a second press."""
        if self.draft.changed() and not self.draft.builtin and self.pending != ("leave", "home"):
            self.pending = ("leave", "home")
            self.say("Unsaved changes: SAVE them, or press Esc again to drop them.", WARN_COLOR)
            return
        self.app.show("home")

    def preview(self):
        """The starts to show for the stage as it is now. They're drawn again only when its
        settings or the seed change, so the picture holds still while nothing changes."""
        stage = self.draft.stage()
        key = (repr(sorted(stage.values.items())), self.sample_seed)
        if key != self.preview_key:
            self.starts = preview_starts(stage, PREVIEW_STARTS, self.sample_seed)
            self.preview_key = key
        return self.starts

    def resample(self):
        self.sample_seed = self.sample_seed + 1

    def say(self, text, color=LABEL_COLOR):
        self.message, self.message_color = text, color

    # --- Keys and clicks -----------------------------------------------------------------------

    def handle(self, event):
        box = self.draft.name_box
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if box.focused:
                    box.focused = False
                else:
                    self.leave()
            elif event.key == pygame.K_RETURN:
                self.save()
            elif box.handle(event):
                self.pending = None
            elif event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_PAGEUP, pygame.K_PAGEDOWN,
                               pygame.K_HOME, pygame.K_END):
                self.list_event(event)
        elif event.type == pygame.MOUSEWHEEL:
            self.list.handle(event)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.click(event)

    def list_event(self, event):
        """Let the list move its selection, then go through choose() for the rules."""
        before = self.list.selected
        if self.list.handle(event) == "select":
            target = self.list.selected
            self.list.select(before)        # choose() decides whether it really moves.
            self.choose(target)

    def click(self, event):
        position = event.pos
        box = self.draft.name_box
        box.focused = box.rect.collidepoint(position) and not self.draft.builtin
        action = hit(self.buttons, position)
        if action:
            getattr(self, action)()             # "new" -> self.new(), and so on.
            return
        if not self.draft.builtin:
            for editor in self.draft.editors:
                if editor.click(position):
                    self.pending = None
                    return
        self.list_event(event)

    # --- Drawing -------------------------------------------------------------------------------

    def name_rect(self):
        return pygame.Rect(EDIT_LEFT + PADDING + 110, 50, 260, 30)

    def draw(self, surface):
        fonts = self.app.fonts
        mouse = pygame.mouse.get_pos()
        self.camera.follow(self.rocket, PREVIEW_LEFT)
        # The sky behind the panels, without grid labels: they'd show through the panels.
        draw_scene(surface, self.camera, self.rocket, None, None, 0)
        self.buttons = []
        self.draw_list(surface, fonts, mouse)
        self.draw_editor(surface, fonts, mouse)
        self.draw_preview(surface, fonts, mouse)
        draw_controls(surface, fonts, STAGES_CONTROLS)

    def draw_list(self, surface, fonts, mouse):
        panel(surface, MARGIN, MARGIN, PANEL_HEIGHT, LIST_WIDTH)
        header(surface, fonts, MARGIN, MARGIN + 4, "STAGES", f"{len(self.names)}",
               width=LIST_WIDTH)
        self.list.draw(surface, fonts, mouse)
        y = self.list.rect.bottom + 12
        width = (LIST_WIDTH - 2 * PADDING - 2 * 8) / 3
        can_delete = not self.draft.builtin and self.draft.saved_name is not None
        for i, (action, label, enabled) in enumerate([("new", "NEW", True),
                                                      ("copy", "COPY", True),
                                                      ("delete", "DELETE", can_delete)]):
            rect = pygame.Rect(MARGIN + PADDING + i * (width + 8), y, width, BUTTON_HEIGHT)
            armed = self.pending == ("delete", self.draft.saved_name) and action == "delete"
            small_button(surface, fonts, rect, label, mouse, DANGER_COLOR if armed else None,
                         enabled)
            self.buttons.append(Button(rect, action, enabled))

    def draw_editor(self, surface, fonts, mouse):
        draft = self.draft
        panel(surface, EDIT_LEFT, MARGIN, PANEL_HEIGHT, EDIT_WIDTH)
        if draft.builtin:
            badge = "BUILT-IN · LOOK ONLY"
        elif draft.saved_name is None:
            badge = "NEW · NOT SAVED YET"
        else:
            badge = "YOURS · CHANGED" if draft.changed() else "YOURS"
        header(surface, fonts, EDIT_LEFT, MARGIN + 4, "STAGE", badge, width=EDIT_WIDTH)

        left = EDIT_LEFT + PADDING
        label = fonts["label"].render("Name", True, LABEL_COLOR)
        surface.blit(label, label.get_rect(midleft=(left, draft.name_box.rect.centery)))
        draft.name_box.draw(surface, fonts)

        y = header(surface, fonts, EDIT_LEFT, 104, "SETTINGS",
                   "click a chip: default · fixed · range", width=EDIT_WIDTH)
        for editor in draft.editors:
            editor.rect = pygame.Rect(left, y + 4, EDIT_WIDTH - 2 * PADDING, 30)
            editor.draw(surface, fonts, mouse if not draft.builtin else (-1, -1))
            y = y + EDITOR_ROW

        bottom = MARGIN + PANEL_HEIGHT - PADDING
        save = pygame.Rect(EDIT_LEFT + EDIT_WIDTH - PADDING - 120, bottom - BUTTON_HEIGHT - 4,
                           120, BUTTON_HEIGHT + 4)
        can_save = not draft.builtin and draft.changed()
        small_button(surface, fonts, save, "SAVE", mouse, GOOD_COLOR if can_save else None,
                     can_save)
        self.buttons.append(Button(save, "save", can_save))
        if self.message:
            text = fonts["label"].render(self.message, True, self.message_color)
            surface.blit(text, text.get_rect(midleft=(left, save.centery)))

    def draw_preview(self, surface, fonts, mouse):
        panel(surface, PREVIEW_LEFT, MARGIN, PANEL_HEIGHT, PREVIEW_WIDTH)
        y = header(surface, fonts, PREVIEW_LEFT, MARGIN + 4, "PREVIEW",
                   f"{PREVIEW_STARTS} STARTS", width=PREVIEW_WIDTH)
        left, width = PREVIEW_LEFT + PADDING, PREVIEW_WIDTH - 2 * PADDING
        world = PreviewMap((left, y + 4, width, 380))
        world.rect.height = round(world.scale * WORLD_TOP)       # No empty sky above.
        world.draw(surface, self.preview())
        y = world.rect.bottom + 6
        note = fonts["header"].render(f"Arrows: where each start drifts in "
                                      f"{DRIFT_SECONDS:.0f} s", True, LABEL_COLOR)
        surface.blit(note, (left, y))
        y = header(surface, fonts, PREVIEW_LEFT, y + 22, "NOT IN THE PICTURE",
                   width=PREVIEW_WIDTH)
        draw_text_lines(surface, fonts, self.draft.stage(), left, y + 4, width)

        bottom = MARGIN + PANEL_HEIGHT - PADDING
        button = pygame.Rect(left, bottom - BUTTON_HEIGHT - 4, width, BUTTON_HEIGHT + 4)
        small_button(surface, fonts, button, "NEW SAMPLES", mouse)
        self.buttons.append(Button(button, "resample"))

