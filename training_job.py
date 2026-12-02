"""Training in its own process, so the game's window stays smooth while a pilot learns.

    job = TrainingJob("RL-07", stage, steps=1_000_000, processes=True)
    job.start()
    ...every frame:  for message in job.poll(): ...     (never waits)
    ...STOP:         job.stop()                          (the pilot so far is still saved)

The training process runs train() with a `report` that puts each message on a queue, and
a `stop` event the game can set (see train.Reporter for the messages). Training's own
errors arrive as a "failed" message, and if the process dies without a word, poll()
notices and says so too: the game is never left waiting for a training that's gone.

PyTorch is only ever loaded in the training process: importing this file doesn't load it.
"""

import multiprocessing
import queue

FAILED_SILENTLY = "The training process ended without saying why."


def run_training(settings, messages, stop):
    """What the training process does. It runs in a fresh Python, so it imports train
    (and PyTorch) itself."""
    try:
        from train import train

        train(**settings, quiet=True, report=messages.put, stop=stop)
    except Exception as problem:     # Anything at all: the game must hear about it.
        messages.put({"kind": "failed", "error": f"{type(problem).__name__}: {problem}"})


class TrainingJob:
    """One pilot's training, in another process.

    settings: what train() takes, like name, stage, steps, seed, envs, keep, processes,
    start_from, folder. (quiet, report and stop are the job's own business.)
    """

    def __init__(self, **settings):
        self.settings = settings
        self.process = None
        self.ending = None       # The last message: "saved" or "failed", once it's come.

    def start(self):
        # "spawn": the new process starts from a fresh Python. That's the only way on
        # Windows, and the safe way everywhere: nothing of the game's state is copied.
        context = multiprocessing.get_context("spawn")
        self.messages = context.Queue()
        self.stop_event = context.Event()
        # Not a daemon: a daemon process can't start processes of its own, and training
        # with processes=True starts one per rocket.
        self.process = context.Process(target=run_training, daemon=False,
                                       args=(self.settings, self.messages, self.stop_event))
        self.process.start()

    def poll(self):
        """Every message that has arrived since the last poll, oldest first. Waits only in
        one case: the process has ended without a last message (then up to half a second,
        since its very last messages can still be on their way through the queue)."""
        arrived = self.take()
        self.note_ending(arrived)
        if self.ending is None and not self.process.is_alive():
            late = self.take(wait=0.5)
            self.note_ending(late)
            arrived = arrived + late
            if self.ending is None:
                self.ending = {"kind": "failed", "error": FAILED_SILENTLY}
                arrived.append(self.ending)
        return arrived

    def take(self, wait=0.0):
        """Every message waiting in the queue; first waiting up to `wait` seconds for one."""
        taken = []
        try:
            if wait:
                taken.append(self.messages.get(timeout=wait))
            while True:
                taken.append(self.messages.get_nowait())
        except queue.Empty:
            return taken

    def note_ending(self, messages):
        for message in messages:
            if message["kind"] in ("saved", "failed"):
                self.ending = message

    @property
    def finished(self):
        return self.ending is not None

    def stop(self):
        """Ask training to stop at its next step. It then tests and saves the pilot so
        far, and its "saved" message follows."""
        self.stop_event.set()

    def terminate(self):
        """End the process at once, without saving: only for emergencies (and tests)."""
        if self.process is not None and self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=10)
