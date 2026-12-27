"""Storage for named task queue configurations."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtCore import QLockFile


def read_plans(path):
    try:
        plans = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(plans, dict) or any(not name.strip() or name != name.strip() for name in plans):
        raise ValueError("Invalid plan names")
    return plans


def plan_names(path):
    return sorted(read_plans(path), key=str.casefold)


def save_plan(path, name, plan, *, overwrite=False):
    """Return False if a plan already uses the requested name."""
    name = name.strip()
    if not name:
        raise ValueError("Missing plan name")

    def save(plans):
        if name in plans and not overwrite:
            return False
        plans[name] = plan
        return True

    return _update_plans(path, save)


def delete_plan(path, name):
    """Return False if the plan has already been removed."""

    def delete(plans):
        if name not in plans:
            return False
        del plans[name]
        return True

    return _update_plans(path, delete)


def _update_plans(path, update):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + ".lock")
    if not lock.tryLock(0):
        raise OSError(str(lock.error()))
    temporary = None
    try:
        plans = read_plans(path)
        if not update(plans):
            return False
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(plans, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
        return True
    finally:
        try:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        finally:
            lock.unlock()
