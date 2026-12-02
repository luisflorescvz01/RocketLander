"""Saving and loading trained pilots: one folder per pilot.

    pilots/
      RL-01/
        model.zip     the trained network (Stable-Baselines3's own format)
        pilot.json    the manifest: everything needed to use and understand the pilot

The manifest records what the pilot was trained on and, most importantly, the observation
features it expects: a pilot trained before "wind" existed keeps seeing exactly its old
features. No pygame here.
"""

import json
import re
import shutil
from pathlib import Path

PILOTS_FOLDER = Path("pilots")
CHECKPOINT_NAME = "{:09d}.zip"   # 000065536.zip: zeros in front, so names sort by steps.
PILOT_FORMAT = 1             # Bumped when the manifest changes, so old pilots can still load.
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")   # Safe as a folder name.


def check_name(name):
    """Refuse names that would make odd folder names (spaces, slashes, dots...)."""
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"Pilot names use letters, digits, - and _ (up to 32): {name!r}")
    return name


def pilot_folder(name, folder=PILOTS_FOLDER):
    return Path(folder) / check_name(name)


def save_pilot(model, manifest, folder=PILOTS_FOLDER, overwrite=False):
    """Save a trained model and its manifest. Returns the pilot's folder."""
    target = pilot_folder(manifest["name"], folder)
    if target.exists() and not overwrite:
        raise FileExistsError(f"A pilot called {manifest['name']!r} already exists: {target}")
    target.mkdir(parents=True, exist_ok=True)
    model.save(target / "model.zip")
    manifest = dict(manifest, format=PILOT_FORMAT)
    (target / "pilot.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target


def load_manifest(name, folder=PILOTS_FOLDER):
    """A pilot's manifest, as a dictionary."""
    path = pilot_folder(name, folder) / "pilot.json"
    if not path.exists():
        raise FileNotFoundError(f"No pilot called {name!r} in {Path(folder)}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != PILOT_FORMAT:
        raise ValueError(f"Pilot {name!r} uses format {manifest.get('format')}, "
                         f"this code reads format {PILOT_FORMAT}")
    return manifest


def checkpoint_path(name, steps, folder=PILOTS_FOLDER):
    """Where training saved this pilot's network as it was after `steps` steps."""
    return pilot_folder(name, folder) / "checkpoints" / CHECKPOINT_NAME.format(steps)


def delete_pilot(name, folder=PILOTS_FOLDER):
    """Delete a saved pilot: its whole folder, with the network, manifest and checkpoints."""
    target = pilot_folder(name, folder)
    if not (target / "pilot.json").exists():
        # Only ever delete a folder that really is a pilot's.
        raise FileNotFoundError(f"No pilot called {name!r} in {Path(folder)}")
    shutil.rmtree(target)


def lessons(manifest):
    """The lessons the saved network learned in, oldest first ([] for no pilot). Each says
    its stage and the step the network had reached when that lesson ended.

    With --keep best, the saved network is an earlier checkpoint than where training
    stopped: its last lesson ends at that checkpoint (the manifest's "kept"), because the
    steps after it never reached this network.
    """
    if manifest is None:
        return []
    # Pilots saved before lessons were recorded trained on one stage only.
    found = manifest.get("lessons") or [{"stage": manifest["stage"]["name"],
                                         "steps": manifest["steps"]}]
    kept = manifest.get("kept", found[-1]["steps"])
    return found[:-1] + [dict(found[-1], steps=kept)]


def list_pilots(folder=PILOTS_FOLDER):
    """The names of all saved pilots, alphabetically."""
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(path.parent.name for path in folder.glob("*/pilot.json"))
