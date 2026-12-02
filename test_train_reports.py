"""Automated checks for following training from elsewhere: train()'s messages, and stopping
it early (the pilot so far is still saved).

Each test trains a tiny pilot (one rocket, a few thousand steps) in pytest's tmp_path.
"""

import json
import threading

import pytest
import torch

from evaluate import OUTCOMES
from pilot_store import load_manifest
from pilots import TrainedPilot
from stages import BUILTIN_STAGES
from train import train

torch.set_num_threads(1)
ROUND = 2048                 # One round of flying with one rocket: PPO's n_steps.


def tiny(folder, name="tiny", steps=3 * ROUND, stop=None, stop_after=None, **options):
    """Train a tiny pilot, collecting every message. stop_after: set `stop` when a message
    of this kind arrives (like the Lab's STOP being pressed at that moment)."""
    messages = []
    stop = stop or threading.Event()

    def report(message):
        messages.append(message)
        if message["kind"] == stop_after:
            stop.set()

    train(name, BUILTIN_STAGES["Gentle"], steps=steps, envs=1, folder=folder, quiet=True,
          checkpoint_every=ROUND, test_episodes=2, report=report, stop=stop, **options)
    return messages


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    folder = tmp_path_factory.mktemp("full")
    return folder, tiny(folder)


# --- The messages -------------------------------------------------------------------------------

def test_messages_come_in_order_started_first_and_saved_last(full):
    _, messages = full
    kinds = [message["kind"] for message in messages]
    assert kinds[0] == "started" and kinds[-1] == "saved"
    assert set(kinds[1:-1]) == {"progress", "test"}
    assert messages[0] == {"kind": "started", "steps": 0, "goal": 3 * ROUND}


def test_progress_comes_after_every_round_with_the_episodes_that_ended(full):
    _, messages = full
    progress = [m for m in messages if m["kind"] == "progress"]
    assert [m["steps"] for m in progress] == [ROUND, 2 * ROUND, 3 * ROUND]
    seconds = [m["seconds"] for m in progress]
    assert seconds == sorted(seconds)
    episodes = [episode for m in progress for episode in m["episodes"]]
    assert episodes                                   # Episodes do end in 6,000 steps...
    for outcome, total in episodes:
        assert outcome in OUTCOMES and isinstance(total, float)


def test_each_episode_is_reported_exactly_once(tmp_path, monkeypatch):
    # Count the episodes that end with a second, independent watcher: the Progress
    # callback sees the same "done" flags. Every one must be in exactly one message.
    import train as train_module

    ended = []
    real_on_step = train_module.Progress._on_step

    def counting(self):
        ended.extend(done for done in self.locals["dones"] if done)
        return real_on_step(self)

    monkeypatch.setattr(train_module.Progress, "_on_step", counting)
    messages = tiny(tmp_path, steps=4 * ROUND)
    reported = sum(len(m["episodes"]) for m in messages if m["kind"] == "progress")
    assert reported == len(ended) > 0


def test_every_checkpoint_test_is_reported_as_the_manifest_records_it(full):
    folder, messages = full
    tests = [{k: v for k, v in m.items() if k != "kind"} for m in messages if m["kind"] == "test"]
    assert tests == load_manifest("tiny", folder)["tests"]


def test_the_last_message_says_what_was_saved(full):
    folder, messages = full
    manifest = load_manifest("tiny", folder)
    assert messages[-1] == {"kind": "saved", "name": "tiny", "steps": manifest["steps"],
                            "kept": manifest["kept"], "stopped_early": False,
                            "seconds": manifest["training_seconds"]}
    assert manifest["stopped_early"] is False


def test_messages_are_plain_data_another_process_can_receive(full):
    _, messages = full
    json.dumps(messages)                              # Only numbers, text, lists, dicts.


# --- Stopping -----------------------------------------------------------------------------------

def test_stop_ends_training_early_and_still_saves_the_pilot_so_far(tmp_path):
    messages = tiny(tmp_path, steps=10 * ROUND, stop_after="progress")
    manifest = load_manifest("tiny", tmp_path)
    # Stopped at the very next step after the first round: one step into the second.
    assert manifest["steps"] == ROUND + 1 and manifest["stopped_early"] is True
    assert messages[-1]["stopped_early"] is True
    assert manifest["tests"][-1]["steps"] == ROUND + 1        # The network as it stopped...
    TrainedPilot("tiny", tmp_path)                            # ...saved, and it loads.


def test_a_stop_before_training_starts_still_leaves_a_pilot(tmp_path):
    stop = threading.Event()
    stop.set()
    tiny(tmp_path, stop=stop)
    manifest = load_manifest("tiny", tmp_path)
    assert manifest["steps"] == 1 and manifest["stopped_early"] is True


def test_a_continued_pilot_counts_from_where_it_was(tmp_path):
    tiny(tmp_path, name="first", steps=ROUND)
    messages = tiny(tmp_path, name="second", steps=ROUND, start_from="first")
    first = load_manifest("first", tmp_path)
    assert messages[0] == {"kind": "started", "steps": first["steps"],
                           "goal": first["steps"] + ROUND}
    # Then its starting test: the saved network, tested before learning anything new.
    assert messages[1]["kind"] == "test" and messages[1]["steps"] == first["steps"]


def test_without_report_or_stop_training_works_as_before(tmp_path):
    train("plain", BUILTIN_STAGES["Gentle"], steps=ROUND, envs=1, folder=tmp_path, quiet=True,
          test_episodes=1)
    assert load_manifest("plain", tmp_path)["stopped_early"] is False
