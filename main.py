"""RocketLander: opens the window and runs the screens. Each screen lives in its own file.

Run it with:  .\\.venv\\Scripts\\python.exe main.py
"""

import pygame

from scene import HEIGHT, WIDTH
from screen_flight import FlightScreen
from screen_home import HomeScreen
from screen_lab import LabScreen
from screen_pilots import PilotsScreen
from screen_stages import StagesScreen
from screen_watch import WatchScreen
from screens import App

FPS = 60                     # Frames per second we aim for.


def make_app():
    """The App with every screen added, showing Home. (Separate from main() for tests.)"""
    app = App()
    app.add("home", HomeScreen(app))
    app.add("flight", FlightScreen(app))
    app.add("stages", StagesScreen(app))
    app.add("pilots", PilotsScreen(app))
    app.add("watch", WatchScreen(app))
    app.add("lab", LabScreen(app))
    app.show("home")
    return app


def main():
    pygame.init()                                       # Start pygame's modules.
    surface = pygame.display.set_mode((WIDTH, HEIGHT))  # Open the window.
    pygame.display.set_caption("RocketLander")
    clock = pygame.time.Clock()                         # Keeps the loop at a steady speed.
    app = make_app()

    while app.running:
        # Events, update and drawing: the current screen does all three.
        app.frame(pygame.event.get(), surface)
        pygame.display.flip()                           # Show the finished frame.
        clock.tick(FPS)                                 # At most FPS frames per second.

    app.close()                                         # Stop anything still running...
    pygame.quit()                                       # ...and close the window cleanly.


if __name__ == "__main__":
    main()
