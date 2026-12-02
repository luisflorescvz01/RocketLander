"""Screens: the game is a set of screens (Home, Fly, ...), and the App shows one at a time.

Every screen does the same three things each frame, so the App can run any of them:

    handle(event)   react to one thing the player did (a key, a click)
    update()        move time on by one frame (physics, animations)
    draw(surface)   paint the whole window

A screen changes to another with self.app.show("name"). New screens (the Training Lab,
Pilots, Stages) just add themselves to the App: nothing else has to change.
"""

import pygame

from hud import load_fonts


class Screen:
    """The shape every screen has. Each method does nothing unless a screen needs it."""

    def __init__(self, app):
        self.app = app           # To reach the fonts, and to change screens.

    def enter(self):
        """Called every time this screen is shown."""

    def handle(self, event):
        """React to one event."""

    def update(self):
        """Move time on by one frame."""

    def draw(self, surface):
        """Paint the whole window."""

    def close(self):
        """Called once when the game closes, to tidy up (like a training still running)."""


class App:
    """Holds the screens, the current one, and what they all share (like the fonts)."""

    def __init__(self):
        self.fonts = load_fonts()                         # For the panels and buttons.
        self.small_font = pygame.font.SysFont("consolas", 13)    # For grid labels.
        self.screens = {}
        self.current = None
        self.running = True

    def add(self, name, screen):
        self.screens[name] = screen

    def show(self, name):
        """Make another screen the current one."""
        self.current = self.screens[name]
        self.current.enter()

    def quit(self):
        self.running = False

    def close(self):
        """The game is closing: let every screen tidy up."""
        for screen in self.screens.values():
            screen.close()

    def frame(self, events, surface):
        """One frame: the events go to the current screen, then it updates and draws."""
        for event in events:
            if event.type == pygame.QUIT:                 # The window's X button.
                self.quit()
            else:
                # A screen may change screens while handling an event: the rest of this
                # frame's events then go to the new one.
                self.current.handle(event)
        self.current.update()
        self.current.draw(surface)
