"""Read literal META labels and load one trusted local package for the duration of its use."""

import ast
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from uuid import uuid4


def literal_fields(node):
    if not isinstance(node, ast.Dict):
        return {}
    fields = {}
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            fields.update(literal_fields(value))
        elif isinstance(key, ast.Constant) and isinstance(key.value, str):
            fields[key.value] = value
    return fields


def meta_label(fields, fallback):
    name = fields.get("name")
    if isinstance(name, ast.Constant) and isinstance(name.value, str) and name.value:
        return name.value
    return fallback


def meta_hidden(fields) -> bool:
    hidden = fields.get("hidden")
    return isinstance(hidden, ast.Constant) and hidden.value is True


def meta_fields(path: Path) -> dict:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    entries = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [statement.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id == "META":
                entries = literal_fields(statement.value)
            elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                  and target.value.id == "META" and isinstance(target.slice, ast.Constant)
                  and isinstance(target.slice.value, str)):
                entries[target.slice.value] = statement.value
    return entries


@contextmanager
def local_meta(path: Path):
    from src.workshop.store import execution_path

    with execution_path(path) as source, _load(source.resolve()) as meta:
        yield meta


@contextmanager
def _load(path: Path):
    package = f"_local_{uuid4().hex}"
    module = ModuleType(package)
    module.__file__ = str(path)
    module.__package__ = package
    module.__path__ = [str(path.parent)]
    sys.modules[package] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
        meta = getattr(module, "META", None)
        if not isinstance(meta, dict):
            raise ValueError("META must be a dictionary")
        yield meta
    finally:
        for name in tuple(sys.modules):
            if name == package or name.startswith(package + "."):
                sys.modules.pop(name, None)
