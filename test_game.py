"""One player's whole session, end to end, with real keys and clicks.

Make a stage, train a pilot on it in the Training Lab (a real training process, and a real
checkpoint flying in the viewport), then find the pilot on the Pilots screen, test it and
watch it fly, and quit. Every screen of Phase 4 working together.

It runs in an empty folder (the game's stages/ and pilots/ start empty there), and trains
a tiny pilot (one rocket, 2,048 steps) so it ends in seconds rather than minutes.
"""

import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Draw without a screen.

import pygame
import pytest

import screen_lab
import screen_pilots
from main import make_app
from pilot_store import list_pilots, load_manifest
from scene import HEIGHT, WIDTH
from screen_home import CHOICES
from stage_store import list_stages, load_stage

LIMIT = 300                  # Seconds any one wait may take: a hang fails instead.


class Player:
    """Presses keys and clicks buttons, one frame at a time, like a person would."""

    def __init__(self, app):
        self.app = app
        self.surface = pygame.Surface((WIDTH, HEIGHT))

    @property
    def screen(self):
        return self.app.current

    def frame(self, *events):
        self.app.frame(list(events), self.surface)

    def key(self, k, text=""):
        self.frame(pygame.event.Event(pygame.KEYDOWN, key=k, unicode=text, mod=0, scancode=0))

    def type(self, text):
        for character in text:
            self.key(pygame.K_a, character)

    def click(self, rect):
        self.frame(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=1))

    def press(self, action):
        """Click the button for this action, as the screen drew it."""
        self.frame()
        button = next(b for b in self.screen.buttons if b.action == action)
        assert button.enabled, f"{action!r} is faded"
        self.click(button.rect)

    def open_from_home(self, name):
        while self.screen is not self.app.screens["home"]:
            self.key(pygame.K_ESCAPE)
        while CHOICES[self.screen.selected][0] != name:
            self.key(pygame.K_DOWN)
        self.key(pygame.K_RETURN)
        assert self.screen is self.app.screens[name]

    def wait_for(self, condition, what):
        deadline = time.monotonic() + LIMIT
        while not condition():
            assert time.monotonic() < deadline, f"waited too long for {what}"
            self.frame()
            time.sleep(0.01)


@pytest.fixture
def player(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                       # The game's folders start empty.
    monkeypatch.setattr(screen_lab, "ENVS", 1)        # A tiny training...
    monkeypatch.setattr(screen_lab, "PROCESSES", False)
    monkeypatch.setattr(screen_lab, "STEP_CHOICES", [2048, 1_000_000])
    monkeypatch.setattr(screen_pilots, "TEST_EPISODES", 3)    # ...and a short test.
    pygame.init()
    app = make_app()
    yield Player(app)
    app.close()                                       # Never leave a training running.


def test_make_a_stage_train_a_pilot_on_it_test_it_and_watch_it(player):
    # --- Stages: a new stage, starting high up, saved as "Hop" ---------------------------
    player.open_from_home("stages")
    player.press("new")
    for _ in player.screen.draft.name_box.text:       # Clear the suggested name...
        player.key(pygame.K_BACKSPACE)
    player.type("Hop")                                 # ...and type one.
    player.frame()
    altitude = player.screen.draft.editors[0]
    player.click(altitude.buttons[0].rect)            # Altitude: default -> fixed...
    for _ in range(4):
        player.frame()
        more = next(b for b in altitude.buttons if b.action == ("value", +1))
        player.click(more.rect)                       # ...then up 4 steps: 40 -> 60 m.
    player.key(pygame.K_RETURN)                       # Save.
    assert list_stages() == ["Hop"] and load_stage("Hop").values == {"height": 60.0}

    # --- The Training Lab: train RL-01 on Hop --------------------------------------------
    player.open_from_home("lab")
    lab = player.screen
    assert lab.name_box.text == "RL-01"
    while lab.value("stage") != "Hop":
        player.press(("change", "stage", +1))
    player.press(("change", "steps", -1))             # 1,000,000 -> 2,048
    player.press("start")
    player.wait_for(lambda: lab.progress.finished, "the training to end")
    assert lab.progress.status == "saved", lab.progress.error
    manifest = load_manifest("RL-01")
    assert manifest["stage"]["name"] == "Hop" and manifest["steps"] == 2048
    player.wait_for(lambda: lab.view is not None or lab.view_problem, "the viewport")
    assert lab.view_problem is None and lab.view.rocket.settings.height == 60

    # --- Pilots: it's there, on its own stage; test it, then watch it --------------------
    player.press("see_pilots")
    pilots = player.screen
    assert pilots is player.app.screens["pilots"] and pilots.selected() == "RL-01"
    assert pilots.stage_name() == "Hop"
    player.press("evaluate")
    player.wait_for(lambda: ("RL-01", "Hop") in pilots.reports, "the test")
    report = pilots.reports[("RL-01", "Hop")]
    assert len(report.results) == 3
    assert all(result.start.height == 60 for result in report.results)

    player.press("watch")
    watch = player.screen
    player.wait_for(lambda: watch.watcher is not None or watch.problem, "the pilot to load")
    assert watch.problem is None
    for _ in range(30):
        player.frame()
    assert watch.watcher.rocket.time > 0              # It's flying.

    # --- And home, and quit ----------------------------------------------------------------
    player.key(pygame.K_ESCAPE)                       # Back to Pilots...
    player.key(pygame.K_ESCAPE)                       # ...Home...
    assert player.screen is player.app.screens["home"]
    player.key(pygame.K_ESCAPE)                       # ...and quit.
    assert not player.app.running
    assert list_pilots() == ["RL-01"]
