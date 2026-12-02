"""Automated checks for training in its own process: its messages arrive, STOP saves the
pilot so far, and nothing goes wrong silently.

Each test starts a real training process with a tiny pilot (one rocket, a few thousand
steps) in tmp_path. Starting a process takes a few seconds, so these are slower tests.
"""

import queue
import subprocess
import sys
import time

import pytest

from pilot_store import load_manifest
from stages import BUILTIN_STAGES
from training_job import FAILED_SILENTLY, TrainingJob

ROUND = 2048
LIMIT = 180                  # Seconds a test waits at most: a hang fails instead of waiting.


@pytest.fixture
def jobs():
    """Every job a test starts; any still running at the end is ended."""
    started = []
    yield started
    for job in started:
        job.terminate()


def start(jobs, folder, name="tiny", steps=2 * ROUND, envs=1, **settings):
    job = TrainingJob(name=name, stage=BUILTIN_STAGES["Gentle"], steps=steps, envs=envs,
                      folder=folder, checkpoint_every=ROUND, test_episodes=2, **settings)
    job.start()
    jobs.append(job)
    return job


def collect(job, until=None):
    """Poll like the game does, until `until` (a message kind) arrives or the job ends."""
    messages = []
    deadline = time.monotonic() + LIMIT
    while time.monotonic() < deadline:
        messages = messages + job.poll()
        if job.finished or (until and any(m["kind"] == until for m in messages)):
            return messages
        time.sleep(0.05)
    raise AssertionError(f"nothing came in {LIMIT} s: {messages}")


# --- A training in another process -------------------------------------------------------------

def test_a_job_trains_and_saves_a_pilot_in_another_process(jobs, tmp_path):
    job = start(jobs, tmp_path)
    messages = collect(job)
    kinds = [message["kind"] for message in messages]
    assert kinds[0] == "started" and kinds[-1] == "saved" and "progress" in kinds
    assert job.ending["stopped_early"] is False
    assert load_manifest("tiny", tmp_path)["steps"] == 2 * ROUND
    job.process.join(timeout=30)
    assert job.process.exitcode == 0                  # It ended cleanly by itself.


def test_poll_never_waits_while_training_runs(jobs, tmp_path):
    job = start(jobs, tmp_path, steps=50 * ROUND)
    for _ in range(20):
        started = time.perf_counter()
        job.poll()
        assert time.perf_counter() - started < 0.05   # Well under a frame (16.7 ms is 60 fps).
    job.terminate()


def test_stop_saves_the_pilot_so_far(jobs, tmp_path):
    job = start(jobs, tmp_path, steps=100 * ROUND)
    collect(job, until="progress")                    # It's learning...
    job.stop()                                        # ...STOP.
    messages = collect(job)
    assert messages[-1]["kind"] == "saved" and messages[-1]["stopped_early"] is True
    manifest = load_manifest("tiny", tmp_path)
    assert manifest["stopped_early"] is True and manifest["steps"] < 100 * ROUND


def test_a_training_error_arrives_as_a_message(jobs, tmp_path):
    collect(start(jobs, tmp_path, name="taken", steps=ROUND))
    job = start(jobs, tmp_path, name="taken")         # The same name again.
    messages = collect(job)
    assert messages == [job.ending]
    assert job.ending["kind"] == "failed" and "FileExistsError" in job.ending["error"]


def test_a_process_that_dies_without_a_word_is_noticed(jobs, tmp_path):
    job = start(jobs, tmp_path, steps=100 * ROUND)
    collect(job, until="started")
    job.terminate()                                   # Like a crash: no last message.
    messages = collect(job)
    assert messages[-1] == {"kind": "failed", "error": FAILED_SILENTLY}


def test_rockets_can_fly_in_their_own_processes_inside_the_job(jobs, tmp_path):
    collect(start(jobs, tmp_path, steps=ROUND, envs=2, processes=True))
    assert load_manifest("tiny", tmp_path)["processes"] is True


# --- The moment a process ends, with fakes: no timing luck -------------------------------------

class LateQueue:
    """A queue whose messages arrive only when someone waits for them, like the last ones
    from a process that has just ended."""

    def __init__(self, late):
        self.late = list(late)

    def get_nowait(self):
        raise queue.Empty

    def get(self, timeout):
        if self.late:
            return self.late.pop(0)
        raise queue.Empty


class Ended:
    def is_alive(self):
        return False


def ended_job(late):
    job = TrainingJob(name="x")
    job.messages, job.process = LateQueue(late), Ended()
    return job


def test_last_messages_still_on_their_way_are_waited_for():
    saved = {"kind": "saved", "name": "x"}
    job = ended_job([saved])
    assert job.poll() == [saved] and job.ending == saved      # Not "failed".


def test_a_process_gone_with_nothing_more_to_say_has_failed():
    job = ended_job([])
    assert job.poll() == [{"kind": "failed", "error": FAILED_SILENTLY}]
    assert job.finished


def test_importing_the_job_doesnt_load_pytorch():
    # The game imports training_job; only the training process may load PyTorch.
    code = "import sys, training_job; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True)
    assert result.stdout.splitlines()[-1] == "False"
