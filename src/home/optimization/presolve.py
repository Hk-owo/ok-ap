"""Read the offline catalog without importing game data or running a solver."""

import hashlib
import io
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np

ASSETS = Path(__file__).resolve().parents[3] / "assets"
SCHEMA = 2
RUNTIME_ARRAYS = frozenset(
    {
        "food_ptr",
        "food_width",
        "food_options",
        "mill_option",
        "variant_ptr",
        "row_scale",
        "col_scale",
        "eta",
        "closure",
        "pareto_ptr",
        "pareto_cols",
        "critical_depth",
        "bottleneck_weight",
    }
)


def source_hash():
    digest = hashlib.sha256()
    for name in ("recipes/recipes.json", "orders/orders.json"):
        data = (ASSETS / "home" / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class CompiledCatalog:
    """Rows are item_ids, columns are grouped by item via variant_ptr. Bits use little-endian order."""

    item_ids: tuple[int, ...]
    index: Mapping[int, int]
    buildings: tuple[str, ...]
    arrays: Mapping[str, np.ndarray]
    source_sha256: str
    table_sha256: str

    def closure(self, item, kiln, target):
        bits = self.arrays["closure"][int(kiln), int(target), self.index[item]]
        indices = np.flatnonzero(np.unpackbits(bits, bitorder="little"))
        return frozenset(self.item_ids[i] for i in indices)

    def food_choices(self, item):
        i = self.index[item]
        start, end = self.arrays["food_ptr"][i : i + 2]
        return self.arrays["food_options"][start:end, : self.arrays["food_width"][i]]


@cache
def load_catalog() -> CompiledCatalog | None:
    """Cache failure too. A missing or stale optional asset must never block planning."""
    try:
        folder = ASSETS / "data"
        meta = json.loads((folder / "home_planner_meta.json").read_bytes())
        checksum = meta.pop("metadata_sha256")
        if fingerprint(meta) != checksum or meta["schema"] != SCHEMA or meta["source_sha256"] != source_hash():
            raise ValueError("metadata, schema or source mismatch")
        raw = (folder / "home_planner.npz").read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["npz_sha256"]:
            raise ValueError("NPZ checksum mismatch")
        arrays = {}
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if set(archive.files) != RUNTIME_ARRAYS:
                raise ValueError("unexpected runtime array set")
            for name in archive.files:
                a = archive[name]
                # Back by immutable bytes so callers cannot restore WRITEABLE.
                arrays[name] = np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)
        ids = tuple(meta["item_ids"])
        return CompiledCatalog(
            ids,
            MappingProxyType({k: i for i, k in enumerate(ids)}),
            tuple(meta["buildings"]),
            MappingProxyType(arrays),
            meta["source_sha256"],
            meta["table_sha256"],
        )
    except Exception as exc:
        logging.getLogger(__name__).warning("Home planner catalog unavailable, using live recipes: %s", exc)
        return None
