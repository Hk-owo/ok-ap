"""Local combat plans. Only the selected plan is imported."""

from __future__ import annotations

import ast
import json
import os
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from inspect import isabstract, signature
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, Protocol, cast

from PySide6.QtCore import QLockFile
from typing_extensions import TypedDict

from src.char import BASE_CHAR_NAME, normalize_binding_name
from src.char.base_char import BaseChar
from src.combat.base_scheduler import BaseScheduler
from src.combat.char_factory import CharFactory
from src.combat.event_scheduler.meta import META as EVENT_META
from src.combat.meta import META
from src.core.local_meta import local_meta, local_package, meta_fields, meta_label
from src.core.user_data import COMBAT_DIR
from src.image.team_portraits import SLOT_COUNT
from src.workshop import store as workshop_store
from src.workshop.package import MARKER

if TYPE_CHECKING:
    from src.combat.combat import Combat


class _IndexedChars(Protocol):
    def __getitem__(self, index: int, /) -> type[BaseChar] | None: ...


class CombatMeta(TypedDict, extra_items=object):
    name: NotRequired[str]
    scheduler: Callable[[Combat], BaseScheduler]
    chars: Iterable[type[BaseChar] | None] | _IndexedChars
    matches_team: NotRequired[Callable[[tuple[str, ...]], bool]]


class ValidatedCombatMeta(TypedDict, extra_items=object):
    name: NotRequired[str]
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


# Reserved namespace, distinct from all Windows directory names.
EVENT_KEY = "builtin:event_scheduler"
BUILTIN_PLANS = {EVENT_KEY: EVENT_META}


def _check_plan(key: str, *, check_exists: bool = False) -> None:
    if key in BUILTIN_PLANS:
        return
    path = _plan_path(key)
    if check_exists and not path.is_file():
        raise FileNotFoundError(path)


def _plan_path(key: str) -> Path:
    if not key or ":" in key or Path(key).name != key or key in (".", ".."):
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
            result[key] = meta_label(meta_fields(_plan_path(key)), key)
        except (OSError, SyntaxError, ValueError):
            # Keep a broken plan selectable so the page can show its error.
            result[key] = key
    result.update({key: str(meta["name"]) for key, meta in BUILTIN_PLANS.items()})
    return result


def selected_plans() -> tuple[str, ...]:
    """Read the ordered custom combat plan priority list. The built-in fallback is implicit."""
    selection = COMBAT_DIR / "selected.json"
    try:
        data = json.loads(selection.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ()
    if not isinstance(data, dict):
        raise ValueError(f"Invalid combat selection: {selection}")
    if "plans" in data:
        raw_plans = data["plans"]
        if not isinstance(raw_plans, list):
            raise ValueError(f"Invalid combat selection: {selection}")
        result: list[str] = []
        seen: set[str] = set()
        for key in raw_plans:
            if not isinstance(key, str) or not key:
                raise ValueError(f"Invalid combat selection: {selection}")
            _check_plan(key)
            folded = key.casefold()
            if folded not in seen:
                seen.add(folded)
                result.append(key)
        return tuple(result)
    if "plan" in data and isinstance(data["plan"], str):
        key = data["plan"]
        # Older selections stored the generated default folder by name. A real user folder still wins.
        if not key or (key == "default" and not (COMBAT_DIR / key).exists()):
            return ()
        _check_plan(key)
        return (key,)
    raise ValueError(f"Invalid combat selection: {selection}")


@contextmanager
def _locked_selection():
    """Serialize edits with workshop removal, including edits from other processes."""
    COMBAT_DIR.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str((COMBAT_DIR / "selected.json.lock").absolute()))
    lock.setStaleLockTime(0)
    if not lock.tryLock(5000):
        raise OSError(str(lock.error()))
    try:
        yield selected_plans()
    finally:
        lock.unlock()


def _write_selection(keys: Iterable[str], *, check_exists: bool) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for key in keys:
        if not isinstance(key, str) or not key:
            raise ValueError(f"Invalid combat plan directory: {key!r}")
        _check_plan(key, check_exists=check_exists)
        folded = key.casefold()
        if folded in seen:
            raise ValueError(f"Duplicate combat plan in priority list: {key!r}")
        seen.add(folded)
        normalized.append(key)
    payload = json.dumps({"plans": normalized}, ensure_ascii=False).encode("utf-8")
    workshop_store.atomic_write(COMBAT_DIR / "selected.json", payload)
    return tuple(normalized)


def select_plans(keys: Iterable[str], *, check_exists: bool = True) -> tuple[str, ...]:
    """Explicitly replace the entire list. GUI edits use the individual operations below."""
    with _locked_selection():
        return _write_selection(keys, check_exists=check_exists)


def append_selected_plan(key: str) -> None:
    with _locked_selection() as current:
        # Existing missing entries must stay editable, but a new entry must still exist.
        _check_plan(key, check_exists=True)
        _write_selection((*current, key), check_exists=False)


def move_selected_plan(key: str, delta: int) -> None:
    with _locked_selection() as current:
        if key not in current:
            return
        index = current.index(key)
        target = index + delta
        if 0 <= target < len(current):
            updated = list(current)
            updated[index], updated[target] = updated[target], updated[index]
            _write_selection(updated, check_exists=False)


def remove_selected_plan(key: str) -> bool:
    """Remove a plan from the priority list if present without touching unrelated entries."""
    folded = key.casefold()
    with _locked_selection() as current:
        remaining = tuple(entry for entry in current if entry.casefold() != folded)
        if remaining == current:
            return False
        _write_selection(remaining, check_exists=False)
        return True


def load_plan(key: str):
    if key in BUILTIN_PLANS:
        return nullcontext(BUILTIN_PLANS[key])
    return local_meta(_plan_path(key)) if key else nullcontext(META)


@dataclass(frozen=True)
class PlanPreview:
    """Pure-value plan summary safe to cache across GUI refreshes without keeping temp modules alive."""

    display_name: str
    required: tuple[str, ...] = ()
    has_matches_team: bool = False
    is_workshop: bool = False
    version: str = ""
    description: str = ""
    error: str = ""


def _read_manifest(folder: Path) -> dict[str, object] | None:
    with suppress(OSError, ValueError, RecursionError):
        with (folder / "manifest.json").open("rb") as stream:
            data = stream.read(65537)
        if len(data) <= 65536:
            record = json.loads(data.decode("utf-8"))
            if isinstance(record, dict) and record.get("type") == "combat" and record.get("schema_version") == 1:
                return record
    return None


def _literal_str(node: object) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip()
    return ""


def _resolve_static_char_names(meta_path: Path, chars_node: object, factory: CharFactory) -> tuple[str, ...] | None:
    if not isinstance(chars_node, (ast.List, ast.Tuple)):
        return None
    folder = meta_path.parent.resolve()
    parsed: dict[Path, list[ast.stmt]] = {}
    visiting: set[tuple[Path, str]] = set()

    def load_body(path: Path) -> list[ast.stmt] | None:
        if path in parsed:
            return parsed[path]
        try:
            resolved = path.resolve()
            resolved.relative_to(folder)
            if path.is_symlink() or not resolved.is_file():
                return None
            body = ast.parse(resolved.read_bytes(), filename=str(resolved)).body
        except (OSError, SyntaxError, ValueError, RecursionError):
            return None
        parsed[path] = body
        return body

    def resolve_symbol(path: Path, name: str) -> str:
        spec = factory.get_spec(name)
        if spec is not None:
            return spec.canonical_name
        token = (path, name)
        if token in visiting:
            return name
        visiting.add(token)
        try:
            body = load_body(path)
            if body is None:
                return name
            for node in body:
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if (alias.asname or alias.name) != name:
                            continue
                        if node.level and node.module:
                            base = path.parent
                            for _ in range(node.level - 1):
                                base = base.parent
                            target = base.joinpath(*node.module.split(".")).with_suffix(".py")
                            return resolve_symbol(target, alias.name)
                        return resolve_symbol_base(alias.name)
                if isinstance(node, ast.ClassDef) and node.name == name:
                    for base_node in node.bases:
                        if isinstance(base_node, ast.Name):
                            resolved = resolve_symbol(path, base_node.id)
                            if resolved != BASE_CHAR_NAME and factory.get_spec(resolved) is not None:
                                return resolved
                    return name
            return name
        finally:
            visiting.discard(token)

    def resolve_symbol_base(name: str) -> str:
        spec = factory.get_spec(name)
        return spec.canonical_name if spec is not None else name

    result: list[str] = []
    for element in chars_node.elts:
        if isinstance(element, ast.Constant) and element.value is None:
            continue
        if isinstance(element, ast.Starred):
            return None
        if isinstance(element, ast.Name):
            canonical = resolve_symbol(meta_path, element.id)
            if canonical not in result:
                result.append(canonical)
            continue
        return None
    return tuple(result)


def plan_fingerprint(key: str) -> tuple[tuple[str, int, int], ...] | None:
    """Stat plan sources and workshop state without reading or executing Python code."""
    if key in BUILTIN_PLANS:
        return ()
    path = _plan_path(key)
    if not path.is_file():
        return None
    folder = path.parent
    entries: list[tuple[str, int, int]] = []
    has_workshop_marker = False
    pending = [folder]
    try:
        while pending:
            current = pending.pop()
            with os.scandir(current) as scanner:
                for item in scanner:
                    if item.is_dir(follow_symlinks=False):
                        if item.name != "__pycache__":
                            pending.append(Path(item.path))
                        continue
                    if item.name.endswith(".py") or item.name in ("manifest.json", MARKER):
                        if item.name == MARKER:
                            has_workshop_marker = True
                        stat = item.stat(follow_symlinks=False)
                        rel = Path(item.path).relative_to(folder).as_posix()
                        entries.append((rel, stat.st_mtime_ns, stat.st_size))
    except OSError:
        return None
    if has_workshop_marker:
        with suppress(OSError):
            stat = workshop_store.STATE.stat()
            entries.append(("__workshop_state__", stat.st_mtime_ns, stat.st_size))
    entries.sort()
    return tuple(entries)


def static_plan_preview(key: str, factory: CharFactory, display_name: str) -> PlanPreview:
    """Build an instant zero-execution preview from manifest.json and META AST fields."""
    if not key or key in BUILTIN_PLANS:
        validated, required = validate_meta(BUILTIN_PLANS[key], factory) if key else validate_meta(META, factory)
        return plan_preview_from_meta(key, validated, required, None, factory, display_name)
    path = _plan_path(key)
    if not path.is_file():
        return PlanPreview(display_name=display_name or key, error=str(FileNotFoundError(path)))
    manifest = _read_manifest(path.parent)
    fields: dict[str, ast.expr] = {}
    parse_error = ""
    try:
        fields = meta_fields(path)
    except (OSError, SyntaxError, ValueError, RecursionError) as exc:
        parse_error = str(exc)
    if parse_error:
        return PlanPreview(
            display_name=display_name or key,
            is_workshop=manifest is not None,
            error=parse_error,
        )

    required = _resolve_static_char_names(path, fields.get("chars"), factory)
    if required is None and manifest is not None:
        requires = manifest.get("requires")
        raw_chars = requires.get("characters") if isinstance(requires, dict) else None
        if isinstance(raw_chars, list):
            deduped: list[str] = []
            for entry in raw_chars:
                if isinstance(entry, str) and entry:
                    canonical = factory.resolve_name(entry)
                    name = canonical if canonical != BASE_CHAR_NAME else entry
                    if name not in deduped:
                        deduped.append(name)
            required = tuple(deduped)

    extra = manifest if manifest is not None else fields
    raw_version = extra.get("version")
    version = raw_version.strip() if isinstance(raw_version, str) else _literal_str(raw_version)
    raw_description = extra.get("description")
    description = raw_description.strip() if isinstance(raw_description, str) else _literal_str(raw_description)
    if not description and manifest is not None:
        description = _literal_str(fields.get("description"))
    return PlanPreview(
        display_name=display_name or _literal_str(fields.get("name")) or key,
        required=required or (),
        has_matches_team="matches_team" in fields,
        is_workshop=manifest is not None,
        version=version,
        description=description,
    )


def plan_preview_from_meta(
    key: str,
    validated: ValidatedCombatMeta,
    required: Mapping[str, type[BaseChar]],
    manifest: dict[str, object] | None,
    factory: CharFactory,
    display_name: str,
) -> PlanPreview:
    raw_name = validated.get("name")
    resolved_name = display_name or (raw_name if isinstance(raw_name, str) and raw_name.strip() else key)
    ordered_required: list[str] = []
    for cls in validated["chars"]:
        if cls is None:
            continue
        name = factory.name_for_behavior(cls)
        if name in required and name not in ordered_required:
            ordered_required.append(name)
    extra = manifest if manifest is not None else validated
    raw_version = extra.get("version")
    version = raw_version.strip() if isinstance(raw_version, str) else ""
    raw_description = extra.get("description") or validated.get("description")
    description = raw_description.strip() if isinstance(raw_description, str) else ""
    return PlanPreview(
        display_name=resolved_name,
        required=tuple(ordered_required),
        has_matches_team=validated.get("matches_team") is not None,
        is_workshop=manifest is not None,
        version=version,
        description=description,
    )


@contextmanager
def load_plan_preview(key: str):
    """Read display metadata from the same snapshot as the selected plan."""
    if not key or key in BUILTIN_PLANS:
        yield BUILTIN_PLANS[key] if key else META, None
        return
    with local_package(_plan_path(key)) as (meta, folder):
        yield meta, _read_manifest(folder)
