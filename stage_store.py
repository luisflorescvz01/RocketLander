"""Your own stages, saved as files next to the built-in ones.

    stages/
      Canyon.json      one stage: its name and values, as Stage.to_dict() gives them

A saved stage works everywhere a built-in one does: in train.py, evaluate.py,
random_pilot.py and experiments.py (by its name), and in the Stages screen. The built-in
stages can't be changed or replaced, so their names are taken. No pygame here.
"""

import argparse
import json
from pathlib import Path

from pilot_store import NAME_PATTERN
from stages import BUILTIN_STAGES, Stage

STAGES_FOLDER = Path("stages")


def check_stage_name(name):
    """Refuse names that would make odd file names, or that a built-in stage already has."""
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"Stage names use letters, digits, - and _ (up to 32): {name!r}")
    if name in BUILTIN_STAGES:
        raise ValueError(f"{name!r} is a built-in stage: choose another name")
    return name


def stage_path(name, folder=STAGES_FOLDER):
    return Path(folder) / f"{check_stage_name(name)}.json"


def save_stage(stage, folder=STAGES_FOLDER, overwrite=False):
    """Save one of your stages. Returns its file."""
    path = stage_path(stage.name, folder)
    if path.exists() and not overwrite:
        raise FileExistsError(f"A stage called {stage.name!r} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stage.to_dict(), indent=2), encoding="utf-8")
    return path


def load_stage(name, folder=STAGES_FOLDER):
    """One of your saved stages. Stage.from_dict() checks every value as it loads."""
    path = stage_path(name, folder)
    if not path.exists():
        raise FileNotFoundError(f"No stage called {name!r} in {Path(folder)}")
    stage = Stage.from_dict(json.loads(path.read_text(encoding="utf-8")))
    if stage.name != name:
        raise ValueError(f"{path.name} holds a stage called {stage.name!r}, not {name!r}")
    return stage


def delete_stage(name, folder=STAGES_FOLDER):
    """Delete one of your saved stages (the built-in ones can't be deleted)."""
    path = stage_path(name, folder)
    if not path.exists():
        raise FileNotFoundError(f"No stage called {name!r} in {Path(folder)}")
    path.unlink()


def list_stages(folder=STAGES_FOLDER):
    """The names of your saved stages, alphabetically."""
    folder = Path(folder)
    if not folder.exists():
        return []
    # key=str.lower: alphabetical for people ("alpha" before "Beta"), where a plain sort
    # would put every capital letter first.
    return sorted((path.stem for path in folder.glob("*.json")), key=str.lower)


def all_stages(folder=STAGES_FOLDER):
    """Every stage by name: the built-in ones first, then yours, alphabetically."""
    stages = dict(BUILTIN_STAGES)
    for name in list_stages(folder):
        stages[name] = load_stage(name, folder)
    return stages


def find_stage(name, folder=STAGES_FOLDER):
    """A stage by name, built-in or saved."""
    if name in BUILTIN_STAGES:
        return BUILTIN_STAGES[name]
    if not NAME_PATTERN.fullmatch(name):
        # A name no saved stage can have (like "my stage") isn't one. A saved file with bad
        # values, though, still says what's wrong with it, from load_stage().
        raise FileNotFoundError(f"No stage called {name!r}")
    return load_stage(name, folder)


def stage_names(folder=STAGES_FOLDER):
    """Every stage's name: the built-in ones first, then yours."""
    return list(BUILTIN_STAGES) + list_stages(folder)


def stage_argument(name):
    """For argparse's type=: turns --stage NAME into the Stage itself. argparse shows an
    ArgumentTypeError as a short message, instead of a long traceback."""
    try:
        return find_stage(name)
    except (FileNotFoundError, ValueError) as problem:
        raise argparse.ArgumentTypeError(
            f"{problem}. The stages are: {', '.join(stage_names())}") from None
