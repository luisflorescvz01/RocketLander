"""RocketLander: fly the rocket with the keyboard. Physics lives in physics.py."""

import math

import pygame

from art import draw_rocket
from effects import Explosion
from hud import (
    FLIGHT_CONTROLS, MENU_CONTROLS, PANELS_BOTTOM, draw_controls, draw_hud, draw_paused,
    draw_result, load_fonts,
)
from menu import MENU_WIDTH, Menu
from physics import DT, ROCKET_HEIGHT, PAD_X, PAD_WIDTH, Rocket

# --- Settings -------------------------------------------------------------
WIDTH, HEIGHT = 1280, 720    # Window size in pixels.
FPS = 60                     # Frames per second we aim for.
GROUND_Y = HEIGHT - 60       # Pixel row where the ground starts (y grows downward).

SKY_COLOR = (225, 235, 240)  # Colors are (red, green, blue), each 0-255.
GRID_COLOR = (205, 218, 224)
GRID_LABEL_COLOR = (120, 135, 142)
GROUND_COLOR = (90, 100, 105)
PAD_COLOR = (40, 50, 55)
PAD_STRIPE_COLOR = (240, 180, 50)

CLOSEST_ZOOM = 30            # The camera never zooms in further than 30 pixels per meter.
THROTTLE_RATE = 0.5          # How fast W/S move the throttle, per second.


class Camera:
    """Decides which part of the world is on screen, and at what zoom."""

    def __init__(self):
        self.center_x = 0.0               # World x shown in the middle of the view, m.
        self.scale = CLOSEST_ZOOM         # Pixels per meter.
        self.view_left = 0                # Pixels on the left kept free (behind the menu).

    def follow(self, rocket, view_left=0):
        """Frame the pad and the rocket (with a margin), as close as CLOSEST_ZOOM allows.

        High up, fitting the height keeps the view zoomed out. As the rocket comes down
        that limit relaxes, so the camera zooms in smoothly for the landing.
        view_left: pixels on the left to keep clear, so the menu doesn't hide the rocket.
        """
        self.view_left = view_left
        margin = ROCKET_HEIGHT
        left = min(PAD_X - PAD_WIDTH / 2, rocket.x - margin)
        right = max(PAD_X + PAD_WIDTH / 2, rocket.x + margin)
        top = rocket.y + margin                    # Highest point that must be visible, m.
        fit_width = (WIDTH - view_left) * 0.9 / (right - left)   # Fit the width, 5% each side.
        fit_height = (GROUND_Y - 20) / top         # Zoom that fits the height, 20 px from the top.
        self.scale = min(CLOSEST_ZOOM, fit_width, fit_height)
        self.center_x = (left + right) / 2

    def view_center(self):
        """The pixel column in the middle of the view (the part not kept free)."""
        return self.view_left + (WIDTH - self.view_left) / 2

    def to_screen_x(self, x_m):
        """Convert a sideways position in meters to a pixel column."""
        return self.view_center() + (x_m - self.center_x) * self.scale

    def to_screen_y(self, height_m):
        """Convert a height in meters (up = +) to a pixel row (down = +)."""
        return GROUND_Y - height_m * self.scale

    def to_screen(self, point):
        """Convert a world point (x, y) in meters to a pixel position."""
        return (self.to_screen_x(point[0]), self.to_screen_y(point[1]))

    def to_world_x(self, x_px):
        """The opposite of to_screen_x: which world x (m) is at this pixel column."""
        return self.center_x + (x_px - self.view_center()) / self.scale


def grid_spacing(scale, min_pixels=50):
    """The smallest round distance (1, 2, 5, 10, 20, 50, ... m) at least min_pixels apart."""
    spacing = 1
    while True:
        for step in (1, 2, 5):
            if step * spacing * scale >= min_pixels:
                return step * spacing
        spacing = spacing * 10


def draw_grid(screen, camera, font, labels_below=0):
    """Light lines at round distances, placed in world meters so they move with the camera.

    Height labels are only drawn below the pixel row labels_below, so they don't show
    through a panel in the top-right corner.
    """
    spacing = grid_spacing(camera.scale)
    # Vertical lines: every multiple of spacing between the window's left and right edges.
    first = math.floor(camera.to_world_x(0) / spacing)
    last = math.ceil(camera.to_world_x(WIDTH) / spacing)
    for i in range(first, last + 1):
        x = camera.to_screen_x(i * spacing)
        pygame.draw.line(screen, GRID_COLOR, (x, 0), (x, GROUND_Y))
    # Horizontal lines: every multiple of spacing above the ground, labeled on the right.
    height = spacing
    while camera.to_screen_y(height) > 0:
        y = camera.to_screen_y(height)
        pygame.draw.line(screen, GRID_COLOR, (0, y), (WIDTH, y))
        if y > labels_below:
            label = font.render(f"{height} m", True, GRID_LABEL_COLOR)
            screen.blit(label, label.get_rect(bottomright=(WIDTH - 6, y - 2)))
        height = height + spacing


def new_flight(settings):
    """Everything a fresh flight starts with: (rocket, throttle, explosion)."""
    return Rocket(settings), 0.0, None


def main():
    pygame.init()                                     # Start pygame's modules.
    screen = pygame.display.set_mode((WIDTH, HEIGHT))  # Open the window.
    pygame.display.set_caption("RocketLander")
    clock = pygame.time.Clock()                       # Keeps the loop at a steady speed.
    hud_fonts = load_fonts()                          # For the panels, result and controls.
    small_font = pygame.font.SysFont("consolas", 13)  # For grid labels.

    menu = Menu()        # The start settings, and the panel to change them.
    camera = Camera()    # Turns world meters into screen pixels, frame by frame.
    # The rocket (all of its state), the keyboard's throttle setting (nudged by W / S), and
    # the explosion (created the moment the rocket explodes).
    rocket, throttle, explosion = new_flight(menu.settings)
    # The game state: what the keys do, whether physics runs, and what gets drawn.
    # "menu" -> (Start) -> "flying" <-> (Space) <-> "paused";  M goes back to "menu".
    state = "menu"

    running = True
    while running:
        # 1. Handle events: things the player did since the last frame.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:             # The window's X button.
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif state == "menu":
                start = False
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    start = True
                elif event.type == pygame.KEYDOWN:
                    menu.handle_key(event.key)        # Arrow keys change the settings.
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    start = menu.click(event.pos) == "start"
                if start:
                    rocket, throttle, explosion = new_flight(menu.settings)
                    state = "flying"
            elif event.type == pygame.KEYDOWN:        # Flying or paused.
                if event.key == pygame.K_SPACE:
                    state = "paused" if state == "flying" else "flying"
                elif event.key == pygame.K_m:
                    state = "menu"
                elif event.key == pygame.K_r:         # Restart with the same settings.
                    rocket, throttle, explosion = new_flight(menu.settings)
                    state = "flying"
                # Z and X jump the throttle straight to full or off: one press, not held.
                elif event.key == pygame.K_z and state == "flying":
                    throttle = 1.0
                elif event.key == pygame.K_x and state == "flying":
                    throttle = 0.0

        if state == "flying":
            # Held keys. Events say "W was pressed"; get_pressed() says "W is down now".
            keys = pygame.key.get_pressed()
            if keys[pygame.K_w]:
                throttle = throttle + THROTTLE_RATE * DT
            if keys[pygame.K_s]:
                throttle = throttle - THROTTLE_RATE * DT
            throttle = min(1.0, max(0.0, throttle))       # Keep it between 0 and 1.
            # A/D aim the nozzle: -1 = full left, +1 = full right, 0 (neither key) = center.
            gimbal_command = keys[pygame.K_d] - keys[pygame.K_a]

            # 2. Update the game state: one physics step, all done in physics.py.
            rocket.step(throttle, gimbal_command)

            # The explosion only reads the rocket's state; the physics never knows it exists.
            if explosion is None and rocket.exploded():
                explosion = Explosion(rocket.x, rocket.y)
            if explosion is not None:
                explosion.update(DT, (rocket.x, rocket.y))   # The wreck keeps smoking.
        elif state == "menu":
            # No physics in the menu: just show where a flight with these settings starts.
            rocket, throttle, explosion = new_flight(menu.settings)
        # While paused nothing moves: no physics, no explosion. Only drawing goes on.

        # 3. Draw: paint everything again, back to front.
        # Choose this frame's view first. In the menu, keep the rocket clear of the panel.
        camera.follow(rocket, MENU_WIDTH if state == "menu" else 0)
        screen.fill(SKY_COLOR)
        # Behind everything else. During a flight, keep the labels clear of the HUD panels.
        draw_grid(screen, camera, small_font, 0 if state == "menu" else PANELS_BOTTOM)
        pygame.draw.rect(screen, GROUND_COLOR, (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))

        # The pad: a dark slab on the ground with yellow stripes, one per 2 m.
        pad_left = camera.to_screen_x(PAD_X - PAD_WIDTH / 2)
        pad_width_px = PAD_WIDTH * camera.scale
        pygame.draw.rect(screen, PAD_COLOR, (pad_left, GROUND_Y, pad_width_px, 8))
        stripes = int(PAD_WIDTH / 2)
        for i in range(stripes):
            x = pad_left + (i + 0.25) * pad_width_px / stripes
            pygame.draw.rect(screen, PAD_STRIPE_COLOR, (x, GROUND_Y + 2, pad_width_px / stripes / 2, 4))

        draw_rocket(screen, camera, rocket)

        # Fire and smoke go on top of the wreck.
        if explosion is not None:
            explosion.draw(screen, camera, SKY_COLOR)

        # The information on top of everything, depending on the state.
        if state == "menu":
            menu.draw(screen, hud_fonts, GROUND_Y - 12)
            draw_controls(screen, hud_fonts, MENU_CONTROLS)
        else:
            draw_hud(screen, hud_fonts, rocket)
            draw_controls(screen, hud_fonts, FLIGHT_CONTROLS)
            if state == "paused":
                draw_paused(screen, hud_fonts)
            else:
                draw_result(screen, hud_fonts, rocket)

        pygame.display.flip()                         # Show the finished frame.

        clock.tick(FPS)                               # Wait so we run at most FPS frames per second.

    pygame.quit()                                     # Close the window cleanly.


if __name__ == "__main__":
    main()
