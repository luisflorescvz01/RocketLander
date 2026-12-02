"""The Home screen: the first thing you see, with a choice for each part of the game.

A choice opens its screen, if the App has one by that name. The ones still to be built are
shown faded, with the step that will bring them: when that screen is added to the App, its
choice comes alive by itself.
"""

import pygame

from hud import HOME_CONTROLS, LABEL_COLOR, MARGIN, PADDING, VALUE_COLOR, draw_controls, panel
from physics import Rocket
from scene import GROUND_Y, Camera, draw_scene
from screens import Screen
from ui_kit import Button, draw_choice, hit

HOME_WIDTH = 380             # The panel's width, pixels.
CHOICE_HEIGHT = 70
CHOICE_GAP = 10

# (screen name, title, detail, which step brings it if it isn't there yet)
CHOICES = [
    ("flight", "FLY", "Fly the rocket yourself.", None),
    ("lab", "TRAINING LAB", "Train an AI pilot and watch it learn.", "STEP 30"),
    ("pilots", "PILOTS", "Your trained pilots: watch, test, train more.", "STEP 28"),
    ("stages", "STAGES", "Where flights start: make your own.", "STEP 27"),
]


class HomeScreen(Screen):

    def __init__(self, app):
        super().__init__(app)
        self.selected = 0        # Which choice Enter opens; moved with the arrow keys.
        self.buttons = []        # Rebuilt by every draw(), so clicks match what's on screen.
        self.camera = Camera()
        self.rocket = Rocket()   # The default start, standing by in the background.

    def available(self, index):
        """Can this choice be opened? Only if its screen exists."""
        return CHOICES[index][0] in self.app.screens

    def enter(self):
        if not self.available(self.selected):
            self.selected = 0

    def move(self, direction):
        """Select the next (+1) or previous (-1) choice that can be opened."""
        index = self.selected
        for _ in CHOICES:
            index = (index + direction) % len(CHOICES)
            if self.available(index):
                self.selected = index
                return

    def open(self, index):
        if self.available(index):
            self.app.show(CHOICES[index][0])

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.app.quit()
            elif event.key == pygame.K_UP:
                self.move(-1)
            elif event.key == pygame.K_DOWN:
                self.move(+1)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                self.open(self.selected)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            index = hit(self.buttons, event.pos)
            if index is not None:
                self.selected = index
                self.open(index)
        elif event.type == pygame.MOUSEMOTION:
            index = hit(self.buttons, event.pos)
            if index is not None:
                self.selected = index        # The mouse picks, like the arrow keys.

    def draw(self, surface):
        fonts = self.app.fonts
        self.camera.follow(self.rocket, MARGIN + HOME_WIDTH + MARGIN)
        draw_scene(surface, self.camera, self.rocket, None, self.app.small_font, 0)

        x, y = MARGIN, MARGIN
        panel(surface, x, y, GROUND_Y - 12 - y, HOME_WIDTH)
        left = x + PADDING
        y = y + PADDING + 6
        title = fonts["title"].render("ROCKETLANDER", True, VALUE_COLOR)
        surface.blit(title, (left + 6, y))
        y = y + title.get_height()
        subtitle = fonts["label"].render("Land a booster yourself, or teach an AI to.", True,
                                         LABEL_COLOR)
        surface.blit(subtitle, (left + 6, y))
        y = y + subtitle.get_height() + 18

        self.buttons = []
        for index, (_, name, detail, step) in enumerate(CHOICES):
            rect = pygame.Rect(left, y, HOME_WIDTH - 2 * PADDING, CHOICE_HEIGHT)
            enabled = self.available(index)
            draw_choice(surface, fonts, rect, name, detail, selected=index == self.selected,
                        enabled=enabled, note=None if enabled else f"COMING IN {step}")
            self.buttons.append(Button(rect, index, enabled))
            y = y + CHOICE_HEIGHT + CHOICE_GAP

        draw_controls(surface, fonts, HOME_CONTROLS)
