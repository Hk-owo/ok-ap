"""Local combat plans. Only the selected plan is imported."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from inspect import isabstract, signature
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, Protocol, cast

from typing_extensions import TypedDict

from src.char import BASE_CHAR_NAME, normalize_binding_name
from src.char.base_char import BaseChar
from src.combat.base_scheduler import BaseScheduler
from src.combat.char_factory import CharFactory
from src.combat.meta import META
from src.core.local_meta import local_meta, meta_fields, meta_hidden, meta_label
from src.core.user_data import COMBAT_DIR
from src.image.team_portraits import SLOT_COUNT

if TYPE_CHECKING:
    from src.combat.combat import Combat


class _IndexedChars(Protocol):
    def __getitem__(self, index: int, /) -> type[BaseChar] | None: ...


class CombatMeta(TypedDict, extra_items=object):
    name: NotRequired[str]
    hidden: NotRequired[bool]
    scheduler: Callable[[Combat], BaseScheduler]
    chars: Iterable[type[BaseChar] | None] | _IndexedChars
    matches_team: NotRequired[Callable[[tuple[str, ...]], bool]]


class ValidatedCombatMeta(TypedDict, extra_items=object):
    name: NotRequired[str]
    hidden: NotRequired[bool]
    scheduler: Callable[[Combat], BaseScheduler]
    chars: tuple[type[BaseChar] | None, ...]
    matches_team: NotRequired[Callable[[tuple[str, ...]], bool]]


type CombatMetaInput[ValueT] = CombatMeta | ValidatedCombatMeta | dict[str, ValueT]


def validate_meta[ValueT](
    meta: CombatMetaInput[ValueT],
    factory: CharFactory,
) -> tuple[ValidatedCombatMeta, MappingProxyType[str, type[BaseChar]]]:
    """Resolve exactly the same character identities for the settings page and the fight."""
    if not isinstance(meta, dict):
        raise TypeError("Combat metadata must be a dictionary")
    if missing := {"scheduler", "chars"} - meta.keys():
        raise ValueError(f"Missing combat metadata keys: {', '.join(sorted(missing))}")
    raw_name = meta.get("name")
    if "name" in meta and (not isinstance(raw_name, str) or not raw_name.strip()):
        raise ValueError("Combat plan name must be a non-empty string")
    raw_hidden = meta.get("hidden")
    if "hidden" in meta and not isinstance(raw_hidden, bool):
        raise TypeError("Combat plan hidden must be a boolean")
    raw_matches_team = meta.get("matches_team")
    if "matches_team" in meta and not callable(raw_matches_team):
        raise TypeError("Combat plan matches_team must be callable")
    # Keep plan-specific settings available to the scheduler without mutating the source META.
    validated: dict[str, object] = dict(meta)
    try:
        # tuple also accepts sequences that only implement integer __getitem__.
        chars_tuple = tuple(cast(Iterable[object], validated["chars"]))
    except TypeError as exc:
        raise TypeError("Combat metadata 'chars' must be an iterable of character entries") from exc
    if len(chars_tuple) != SLOT_COUNT:
        raise ValueError(f"Combat metadata requires exactly {SLOT_COUNT} character entries")
    overrides: dict[str, type[BaseChar]] = {}
    for char in chars_tuple:
        if char is None:
            continue
        if not isinstance(char, type) or not issubclass(char, BaseChar) or isabstract(char):
            raise TypeError("A combat character must be a concrete BaseChar subclass or None")
        if normalize_binding_name(char.__name__) == BASE_CHAR_NAME:
            raise ValueError("Use None for an unrestricted character")
        name = factory.name_for_behavior(char)
        if name in overrides:
            raise ValueError(f"Duplicate character in combat metadata: {name}")
        overrides[name] = char
    _validate_scheduler(validated["scheduler"])
    validated["chars"] = chars_tuple
    return cast(ValidatedCombatMeta, validated), MappingProxyType(overrides)


def _validate_scheduler(factory: object) -> None:
    if not callable(factory):
        raise TypeError("scheduler must be a BaseScheduler class or factory")
    if isinstance(factory, type) and (not issubclass(factory, BaseScheduler) or isabstract(factory)):
        raise TypeError("scheduler must be a concrete BaseScheduler class")
    try:
        factory_signature = signature(factory)
    except (TypeError, ValueError):
        # Some extension types have no inspectable signature.
        return
    try:
        factory_signature.bind(object())
    except TypeError as exc:
        raise TypeError("scheduler factory must accept a Combat argument") from exc


def _plan_path(key: str) -> Path:
    if not key or Path(key).name != key or key in (".", ".."):
        raise ValueError(f"Invalid combat plan directory: {key!r}")
    folder = COMBAT_DIR / key
    path = folder / "meta.py"
    if folder.is_symlink() or folder.is_junction() or path.is_symlink():
        raise ValueError(f"Invalid combat plan path: {path}")
    return path


def plan_labels() -> dict[str, str]:
    result: dict[str, str] = {"": str(META["name"])}
    for path in sorted(COMBAT_DIR.glob("*/meta.py")):
        key = path.parent.name
        try:
            fields = meta_fields(_plan_path(key))
            if meta_hidden(fields):
                continue
            result[key] = meta_label(fields, key)
        except (OSError, SyntaxError, ValueError):
            # Keep a broken plan selectable so the page can show its error.
            result[key] = key
    return result


def selected_plan() -> str:
    selection = COMBAT_DIR / "selected.json"
    try:
        data = json.loads(selection.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ""
    if not isinstance(data, dict) or not isinstance(data.get("plan"), str):
        raise ValueError(f"Invalid combat selection: {selection}")
    key = data["plan"]
    # Older selections stored the generated default folder by name. A real user folder still wins.
    if key == "default" and not (COMBAT_DIR / key).exists():
        return ""
    return key


def select_plan(key: str):
    if key:
        path = _plan_path(key)
        if not path.is_file():
            raise FileNotFoundError(path)
    COMBAT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=COMBAT_DIR, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"plan": key}, stream, ensure_ascii=False)
        os.replace(temporary, COMBAT_DIR / "selected.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_plan(key: str):
    return local_meta(_plan_path(key)) if key else nullcontext(META)
