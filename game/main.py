"""RocketLander: fly the rocket with the keyboard. Physics lives in physics.py."""

import pygame

from game.effects import Explosion
from game.hud import (
    FLIGHT_CONTROLS, MENU_CONTROLS, PANELS_BOTTOM, draw_controls, draw_hud, draw_paused,
    draw_result, load_fonts,
)
from game.menu import MENU_WIDTH, Menu
from sim.physics import DT, Rocket
from game.scene import GROUND_Y, HEIGHT, WIDTH, Camera, draw_scene

# --- Settings -------------------------------------------------------------
FPS = 60                     # Frames per second we aim for.
THROTTLE_RATE = 0.5          # How fast W/S move the throttle, per second.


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
        # The world. During a flight, keep the grid labels clear of the HUD panels.
        draw_scene(screen, camera, rocket, explosion, small_font,
                   0 if state == "menu" else PANELS_BOTTOM)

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
