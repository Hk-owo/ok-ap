from contextlib import ExitStack, contextmanager
from inspect import signature
from pathlib import Path

from src.core.local_meta import local_meta
from src.core.user_data import HOME_PLANNERS, HOME_PLANS
from src.home.default_planner.planner import DefaultPlanner

from .demand import load_plan, safe_id


def read_plans(ids, items, root=HOME_PLANS):
    plans = {}
    for name in ids:
        path = Path(root) / (safe_id(name) + ".json")
        if not path.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("plan path")
        key, demands = load_plan(path, items)
        if key != name or key in plans:
            raise ValueError(f"ambiguous plan: {name}")
        plans[key] = demands
    return plans


@contextmanager
def planner_package(name="default", root=HOME_PLANNERS):
    path = Path(root) / safe_id(name) / "meta.py"
    if name == "default":
        path = Path(__file__).resolve().parents[1] / "default_planner" / "meta.py"
    elif not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("planner path")
    with ExitStack() as stack:
        try:
            meta = stack.enter_context(local_meta(path))
            if (
                type(meta["api_version"]) is not int
                or meta["api_version"] != 1
                or any(not isinstance(meta[k], str) or not meta[k] for k in ("name", "version", "author"))
            ):
                raise ValueError("invalid planner metadata or api_version")
            cls = meta["planner"]
            if not issubclass(cls, DefaultPlanner):
                raise TypeError("planner must extend DefaultPlanner")
            planner = cls()
            for method, n in (("generate", 1), ("detect_events", 1), ("on_event", 2), ("on_action_result", 3)):
                signature(getattr(planner, method)).bind(*([None] * n))
        except Exception as exc:
            raise ValueError(f"{name} {path}: {exc}") from exc
        yield planner
