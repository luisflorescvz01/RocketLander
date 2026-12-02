"""What the Training Lab shows about a training, worked out from its messages.

A TrainingJob sends messages (see train.Reporter): started, progress after every round
with the episodes that ended in it, every checkpoint test, and saved or failed at the end.
TrainingProgress reads them one by one and keeps what the screen draws:

    status            "waiting", "training", "saved" or "failed" (with the error)
    steps, goal       how far it is, and how far it's going; fraction() of the way
    time_left()       estimated from the speed so far
    landed_curve      the landed rate over the last RECENT episodes, after every round,
    reward_curve      and their average reward, as (steps, value) points for a chart
    strip             the latest STRIP outcomes, oldest first: is it landing more often?
    tests             every checkpoint test; best_test() and latest_test()

No pygame and no PyTorch here: plain bookkeeping, tested by feeding it messages.
"""

from collections import deque

RECENT = 100                 # The curves average over this many latest episodes, like train.py.
STRIP = 200                  # The outcome strip shows this many latest episodes.


class TrainingProgress:

    def __init__(self, recent=RECENT, strip=STRIP):
        self.status = "waiting"
        self.error = None
        self.saved = None        # The "saved" message, once it has come.
        self.start_steps = 0     # Where training began (a continued pilot doesn't begin at 0)...
        self.steps = 0           # ...where it is now...
        self.goal = None         # ...and where it's going.
        self.seconds = 0.0       # Real time spent training so far.
        self.episodes = 0        # Episodes finished, in all.
        self.recent = deque(maxlen=recent)     # (outcome, total reward) of the latest ones.
        self.strip = deque(maxlen=strip)       # Outcomes only, for the strip.
        self.landed_curve = []
        self.reward_curve = []
        self.tests = []

    def add(self, message):
        """Take in one message from the training."""
        kind = message["kind"]
        if kind == "started":
            self.status = "training"
            self.start_steps = self.steps = message["steps"]
            self.goal = message["goal"]
        elif kind == "progress":
            self.steps, self.seconds = message["steps"], message["seconds"]
            for outcome, total in message["episodes"]:
                self.recent.append((outcome, total))
                self.strip.append(outcome)
            self.episodes = self.episodes + len(message["episodes"])
            if self.recent:          # No point until some episode has ended.
                landed = sum(outcome == "landed" for outcome, _ in self.recent)
                self.landed_curve.append((self.steps, landed / len(self.recent)))
                reward = sum(total for _, total in self.recent) / len(self.recent)
                self.reward_curve.append((self.steps, reward))
        elif kind == "test":
            self.tests.append({key: value for key, value in message.items() if key != "kind"})
        elif kind == "saved":
            self.status, self.saved = "saved", message
            self.steps, self.seconds = message["steps"], message["seconds"]
        elif kind == "failed":
            self.status, self.error = "failed", message["error"]

    def add_all(self, messages):
        for message in messages:
            self.add(message)

    @property
    def finished(self):
        return self.status in ("saved", "failed")

    def fraction(self):
        """How far along, 0 to 1. A stopped training ends short of 1, as it really did."""
        if self.goal is None or self.goal <= self.start_steps:
            return 0.0
        return min(1.0, (self.steps - self.start_steps) / (self.goal - self.start_steps))

    def time_left(self):
        """Seconds still to go at the speed so far, or None before there's a speed to go by."""
        done = self.steps - self.start_steps
        if self.status != "training" or done <= 0 or self.seconds <= 0:
            return None
        return max(0.0, (self.goal - self.steps) * self.seconds / done)

    def best_test(self):
        """The test with the most landings, then the highest reward (as train.py picks)."""
        if not self.tests:
            return None
        return max(self.tests, key=lambda test: (test["landed"], test["reward"]))

    def latest_test(self):
        return self.tests[-1] if self.tests else None


def duration_text(seconds):
    """A duration for people: 45 s, 3 min 05 s, 1 h 02 min."""
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"
