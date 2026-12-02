"""The Fly screen: choose the start settings, then fly the rocket with the keyboard.

This is the whole game as it was before there were screens. Inside it there are still three
states: "menu" -> (Start) -> "flying" <-> (Space) <-> "paused"; M goes back to "menu", and
Esc goes back to the Home screen.
"""

import pygame

from effects import Explosion
from hud import (
    FLIGHT_CONTROLS, MENU_CONTROLS, PANELS_BOTTOM, draw_controls, draw_hud, draw_paused,
    draw_result,
)
from menu import MENU_WIDTH, Menu
from physics import DT, Rocket
from scene import GROUND_Y, Camera, draw_scene
from screens import Screen

THROTTLE_RATE = 0.5          # How fast W/S move the throttle, per second.


def new_flight(settings):
    """Everything a fresh flight starts with: (rocket, throttle, explosion)."""
    return Rocket(settings), 0.0, None


class FlightScreen(Screen):

    def __init__(self, app):
        super().__init__(app)
        self.menu = Menu()       # The start settings, and the panel to change them.
        self.camera = Camera()   # Turns world meters into screen pixels, frame by frame.
        # The rocket (all of its state), the keyboard's throttle setting (nudged by W / S),
        # and the explosion (created the moment the rocket explodes).
        self.rocket, self.throttle, self.explosion = new_flight(self.menu.settings)
        self.state = "menu"

    def enter(self):
        # Always arrive at the start menu. The settings stay as they were last time.
        self.state = "menu"

    def start(self):
        self.rocket, self.throttle, self.explosion = new_flight(self.menu.settings)
        self.state = "flying"

    def handle(self, event):
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.app.show("home")
        elif self.state == "menu":
            start = False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_SPACE, pygame.K_RETURN):
                start = True
            elif event.type == pygame.KEYDOWN:
                self.menu.handle_key(event.key)          # Arrow keys change the settings.
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                start = self.menu.click(event.pos) == "start"
            if start:
                self.start()
        elif event.type == pygame.KEYDOWN:               # Flying or paused.
            if event.key == pygame.K_SPACE:
                self.state = "paused" if self.state == "flying" else "flying"
            elif event.key == pygame.K_m:
                self.state = "menu"
            elif event.key == pygame.K_r:                # Restart with the same settings.
                self.start()
            # Z and X jump the throttle straight to full or off: one press, not held.
            elif event.key == pygame.K_z and self.state == "flying":
                self.throttle = 1.0
            elif event.key == pygame.K_x and self.state == "flying":
                self.throttle = 0.0

    def update(self):
        if self.state == "flying":
            # Held keys. Events say "W was pressed"; get_pressed() says "W is down now".
            keys = pygame.key.get_pressed()
            if keys[pygame.K_w]:
                self.throttle = self.throttle + THROTTLE_RATE * DT
            if keys[pygame.K_s]:
                self.throttle = self.throttle - THROTTLE_RATE * DT
            self.throttle = min(1.0, max(0.0, self.throttle))   # Keep it between 0 and 1.
            # A/D aim the nozzle: -1 = full left, +1 = full right, 0 (neither key) = center.
            gimbal_command = keys[pygame.K_d] - keys[pygame.K_a]

            # One physics step, all done in physics.py.
            self.rocket.step(self.throttle, gimbal_command)

            # The explosion only reads the rocket's state; the physics never knows it exists.
            if self.explosion is None and self.rocket.exploded():
                self.explosion = Explosion(self.rocket.x, self.rocket.y)
            if self.explosion is not None:
                self.explosion.update(DT, (self.rocket.x, self.rocket.y))   # Keeps smoking.
        elif self.state == "menu":
            # No physics in the menu: just show where a flight with these settings starts.
            self.rocket, self.throttle, self.explosion = new_flight(self.menu.settings)
        # While paused nothing moves: no physics, no explosion. Only drawing goes on.

    def draw(self, surface):
        fonts = self.app.fonts
        # Choose this frame's view first. In the menu, keep the rocket clear of the panel.
        self.camera.follow(self.rocket, MENU_WIDTH if self.state == "menu" else 0)
        # The world. During a flight, keep the grid labels clear of the HUD panels.
        draw_scene(surface, self.camera, self.rocket, self.explosion, self.app.small_font,
                   0 if self.state == "menu" else PANELS_BOTTOM)

        # The information on top of everything, depending on the state.
        if self.state == "menu":
            self.menu.draw(surface, fonts, GROUND_Y - 12)
            draw_controls(surface, fonts, MENU_CONTROLS)
        else:
            draw_hud(surface, fonts, self.rocket)
            draw_controls(surface, fonts, FLIGHT_CONTROLS)
            if self.state == "paused":
                draw_paused(surface, fonts)
            else:
                draw_result(surface, fonts, self.rocket)
