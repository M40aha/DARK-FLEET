"""Shared seed and environment helpers. Owner: M6."""
import glob
import importlib.metadata as md
import os
import platform
import random

import numpy as np

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def set_all_seeds(seed: int = 0) -> int:
    """Seed python `random` and numpy. Returns the seed."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    return seed


def get_random_state(seed: int = 0) -> int:
    """Value to pass as random_state= to sklearn / XGBoost."""
    return int(seed)


def check_env() -> bool:
    """Compare installed versions with requirements.txt and the Python version
    in the latest env_snapshot_*.txt. Raises RuntimeError on any mismatch."""
    errors = []
    req = os.path.join(_CODE_DIR, "requirements.txt")
    if not os.path.exists(req):
        raise RuntimeError("requirements.txt not found next to seeds.py")

    for line in open(req):
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, want = line.split("==", 1)
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            got = None
        if got != want:
            errors.append(f"{name}: installed={got}, required={want}")

    snaps = sorted(glob.glob(os.path.join(_CODE_DIR, "env_snapshot_*.txt")))
    if snaps:
        want_py = open(snaps[-1]).readline().split()[1]
        got_py = platform.python_version()
        if got_py != want_py:
            errors.append(f"python: installed={got_py}, required={want_py}")
    else:
        errors.append("no env_snapshot_*.txt found in code/")

    if errors:
        raise RuntimeError(
            "Environment mismatch:\n  " + "\n  ".join(errors)
            + "\nDo NOT fix this yourself. Tell M6."
        )
    return True
