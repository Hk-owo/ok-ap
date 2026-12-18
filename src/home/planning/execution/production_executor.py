"""Atomic production and observation for one building instance."""

import re
from contextlib import contextmanager
from dataclasses import replace

from ok import TaskDisabledException, WaitFailedException

from src.data.home_buildings import HomeBuilding
from src.data.home_recipes import RECIPES_BY_ID
from src.data.page import PageNotFoundError, page_home
from src.home import workshop
from src.home.buildings import BUILDING_GRID
from src.home.planner import Batch
from src.home.production import BatchUnconfirmed, InsufficientMaterials, RecipeNotFoundError
from src.home.reading import HomeReadError
from src.home.workshop import Running
from src.image.home_buildings import _ROW_PITCH
from src.image.stability import hamming_distance, perceptual_hash

from ..data.state import MissingFacts
from ..runtime.models import Action, ActionResult
from ..runtime.registry import HATCH_COLLECT, HATCH_INCUBATE, PRODUCTION_COLLECT
from .executors import claim_production_buildings, ensure_building_list
from .merchandise import offer_matches
from .production import ProductionVisits

POSITION_TOLERANCE = _ROW_PITCH * 0.45
SCAN_SCROLL_TICKS = -9
_PRE_CLICK_ERRORS = (
    InsufficientMaterials,
    RecipeNotFoundError,
    HomeReadError,
    WaitFailedException,
    PageNotFoundError,
    MissingFacts,
)


def scroll_buildings(nav) -> bool:
    grid = nav.task.box_of_screen(*BUILDING_GRID)
    before = None
    attempts = 0
    for frame in nav.task.loop(6, raise_if_time_out=False):
        if not nav.list_ready(frame):
            continue
        current = perceptual_hash(grid.crop_frame(frame))
        if before is None:
            before = current
        elif hamming_distance(before, current) > 3:
            return False
        elif attempts >= 3:
            return True
        nav.task.scroll_relative(0.5, 0.5, SCAN_SCROLL_TICKS, after_sleep=0.2)
        attempts += 1
    raise WaitFailedException("Missing building grid after scrolling")


class ProductionExecutor:
    """Execute single-building production/collect and production-building one-click collect."""

    def __init__(self, task, recipes, capacity, *, panel=None, claim=None):
        self.task = task
        self.recipes = recipes
        self.capacity = capacity
        self.panel = panel or self.open_panel
        self.claim = claim
        self.terminal = None
        self.monitor = False
        self.batches = {}
        self.expect_collection = False
        self.display_rates = {}
        self.positions = {}
        self.active_visit = None
        self.list_nav = None
        self.group_visits = False

    def close_visit(self):
        if self.active_visit is not None:
            _, panel = self.active_visit
            self.active_visit = None
            panel.nav.close()
            self.list_nav = panel.nav

    def leave(self):
        self.leave_buildings()

    def leave_buildings(self):
        """The host page graph starts at the home overview, outside Building Management."""
        self.close_visit()
        nav = self.list_nav
        if nav is None:
            return
        sent = False
        for frame in self.task.loop(time_out=6, raise_if_time_out=False):
            if frame is None:
                continue
            if nav.list_visible(frame):
                if not sent and nav.list_ready(frame):
                    self.task.send_key("esc", after_sleep=0)
                    sent = True
                continue
            if self.task._ui_page_appear_in_frame(page_home, frame):
                self.list_nav = None
                return
        raise WaitFailedException("Building Management did not return to the home overview")

    def before_action(self, action):
        if self.active_visit is not None:
            key, _ = self.active_visit
            if action.behavior != "produce" or key != (action.module, action.params.get("instance", 0)):
                self.close_visit()
        if (
            self.list_nav is None
            or action.behavior == "produce"
            or (action.behavior == "collect" and (action.module, action.params.get("instance", 0)) in self.positions)
        ):
            return
        if (action.module, action.behavior) in (HATCH_COLLECT, HATCH_INCUBATE):
            # The hatch scanner only travels downwards. It exits to main itself.
            self.list_nav.seek(self.list_nav.MAX_SCROLLS + 1, 0)
            self.list_nav = None
            return
        self.leave_buildings()

    @staticmethod
    @contextmanager
    def _close_after(nav):
        try:
            yield
        except BaseException as error:
            try:
                nav.close()
            except Exception as cleanup:
                error.add_note(f"Panel close failed: {cleanup}")
            raise
        else:
            nav.close()

    @contextmanager
    def indexed_panel(self, name, instance, *, retain=False):
        from src.home.production import ProductionPanel

        key = name, instance
        if self.active_visit is not None and self.active_visit[0] == key:
            yield self.active_visit[1]
            return
        self.close_visit()
        nav = ProductionVisits(self.task).nav
        building = HomeBuilding(name)
        ensure_building_list(nav)
        self.list_nav = nav
        page, column, cy = self.positions[key]
        nav.seek(nav.MAX_SCROLLS + 1, 0)
        for _ in range(page):
            if scroll_buildings(nav):
                raise MissingFacts(f"building page unavailable: {name} #{instance}")
        frame = nav.list_frame()
        candidates = [box for (_, col), box in nav.cards(building, frame).items() if col == column]

        def distance(box):
            return abs(box.center()[1] * 1080 / frame.shape[0] - cy)

        target = min(candidates, key=distance, default=None)
        if target is None or distance(target) >= POSITION_TOLERANCE:
            raise MissingFacts(f"building position changed: {name} #{instance}")
        nav.open(building, target)
        self.list_nav = None
        panel = ProductionPanel(nav, building)
        if retain:
            self.active_visit = key, panel
            yield panel
        else:
            try:
                with self._close_after(nav):
                    yield panel
            finally:
                self.list_nav = nav

    @contextmanager
    def open_panel(self, name, *, instance: int | None = None):
        if (name, instance or 0) in self.positions:
            with self.indexed_panel(name, instance or 0) as panel:
                yield panel
            return
        visits = ProductionVisits(self.task)
        seen = 0
        for panel, error in visits.locations(HomeBuilding(name)):
            if error is not None:
                if instance is None or seen == instance:
                    raise MissingFacts(f"building could not open: {name}") from error
                seen += 1
                continue
            if instance is not None and seen != instance:
                visits.nav.close()
                seen += 1
                continue
            with self._close_after(visits.nav):
                yield panel
            return
        raise MissingFacts(f"building not located: {name}")

    def read_remaining(self, action_id):
        name, instance, running = self.batches[action_id]
        with self.indexed_panel(name, instance, retain=True) as panel:
            return workshop.Workshop(panel).remaining(running)

    def on_collected(self, action_ids, outputs):
        self.collected(action_ids, outputs)

    def collected(self, ids, outputs):
        # Collected slots disappear from the physical queue. Virtual slot IDs stay stable.
        removed = [self.batches.pop(key) for key in ids if key in self.batches]
        for key, (name, instance, row) in self.batches.items():
            shift = sum(1 for b, i, done in removed if (name, instance) == (b, i) and done.slot < row.slot)
            if shift:
                self.batches[key] = name, instance, replace(row, slot=row.slot - shift)
        if self.terminal:
            self.terminal.collected(ids, outputs)

    def read_unit_rate(self, panel, frame, machine, seconds) -> tuple[str, float] | None:
        # Only interpret a single-unit, sub-minute preview. The lower line is the original time.
        if not 1 <= seconds < 60 or machine in self.display_rates or panel._quantity(frame) != 1:
            return None
        label = panel._text(frame, (0.683, 0.817, 0.762, 0.841))
        match = re.fullmatch(r"(\d{1,2})[^\d:]*", label)
        if match and 1 <= int(match[1]) <= seconds:
            rate = int(match[1]) / seconds
            self.task.log_info(f"Home unit time: {machine} {match[1]}s / {seconds}s")
            return (machine, rate)
        return None

    def produce(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if action.behavior != "produce":
            raise ValueError(f"unsupported production behavior: {action.module}.{action.behavior}")
        p = action.params
        recipe = self.recipes.recipes[p["recipe"]]
        if action.module not in recipe.buildings:
            raise ValueError(f"invalid building {action.module} for recipe {recipe.id}")
        native = RECIPES_BY_ID[int(recipe.id.split(":")[0])]
        requested = p["quantity"]
        if (
            type(requested) is not int
            or requested <= 0
            or requested % recipe.output
            or requested > self.capacity[action.module, recipe.id]
        ):
            raise ValueError("invalid batch size")
        instance = p.get("instance")
        if self.group_visits and (action.module, instance or 0) in self.positions:
            panel_ctx = self.indexed_panel(action.module, instance or 0, retain=True)
        elif self.panel == self.open_panel and instance is not None:
            panel_ctx = self.open_panel(action.module, instance=instance)
        else:
            panel_ctx = self.panel(action.module)
        track = not action.best_effort or any(s.path for s in action.shares)
        actual = None
        observed_free = None
        unit_rate = None
        try:
            with panel_ctx as panel:
                runs = requested // recipe.output
                options = {}
                terminal = self.terminal
                if terminal is not None and track:
                    options["before_start"] = lambda count, _t=terminal: _t.reserve(
                        int(recipe.item), count * recipe.output
                    )
                frame, free = panel.read_queue("planning free slots")
                if not free:
                    return ActionResult(
                        action.id,
                        "FAILED",
                        reason="queue occupied",
                        observed_free_slots=(action.module, instance or 0, 0),
                    )
                if any(len(slot.options) > 1 for slot in native.ingredients):
                    job = Batch(
                        int(recipe.item),
                        runs,
                        recipe.selections or tuple((int(k), v) for k, v in recipe.inputs.items()),
                    )
                    running = workshop.Workshop(panel).enqueue(job, **options)
                    if running is None:
                        return ActionResult(
                            action.id,
                            "FAILED",
                            reason="queue occupied",
                            observed_free_slots=(action.module, instance or 0, 0),
                        )
                    actual = running.batch.quantity
                else:
                    preview = panel.open_recipe(frame, native)
                    if "unit_price" in p and not offer_matches(panel, preview, native, p["unit_price"]):
                        return ActionResult(action.id, "FAILED", reason="workshop offer changed")
                    if self.monitor:
                        unit_rate = self.read_unit_rate(
                            panel, preview, f"{action.module}#{instance or 0}", recipe.seconds
                        )
                    started = ProductionVisits.start(panel, native, runs, expected_free=free, **options)
                    actual = started.quantity
                    if self.monitor:
                        running = Running(Batch(int(recipe.item), actual, ()), started.slot, started.started)
                observed_free = (action.module, instance or 0, max(0, free - 1))
                if self.monitor and track:
                    self.batches[action.id] = (action.module, instance or 0, running)
        except TaskDisabledException:
            raise
        except BatchUnconfirmed as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        except (*_PRE_CLICK_ERRORS, TimeoutError) as exc:
            if actual is None and isinstance(exc, TimeoutError):
                return ActionResult(action.id, "UNKNOWN", reason=str(exc))
            if actual is None:
                return ActionResult(action.id, "FAILED", reason=str(exc))
            self.task.log_warning(f"Home production confirmed but panel close failed: {exc}")

        confirmed = actual * recipe.output
        if self.terminal is not None and track and 0 < confirmed <= requested:
            self.terminal.started(int(recipe.item), confirmed, recipe.costs(confirmed), action)
        self.task.log_info(
            f"Home production: {action.module} #{(instance or 0) + 1} · {native.name} · {confirmed}/{requested}"
        )
        if unit_rate is not None and 0 < confirmed <= requested:
            machine, rate = unit_rate
            self.display_rates[machine] = rate
        if confirmed == requested:
            return ActionResult(action.id, "SUCCESS", confirmed, unit_rate=unit_rate, observed_free_slots=observed_free)
        if 0 < confirmed < requested:
            return ActionResult(action.id, "PARTIAL", confirmed, unit_rate=unit_rate, observed_free_slots=observed_free)
        return ActionResult(action.id, "UNKNOWN", reason="confirmed quantity out of range")

    def collect_production(self, action: Action) -> ActionResult:
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if (action.module, action.behavior) != PRODUCTION_COLLECT:
            raise ValueError(f"unsupported production collect action: {action.module}.{action.behavior}")
        expect_output = bool(action.params.get("expect_output", self.expect_collection))
        try:
            claimed = (self.claim or claim_production_buildings)(self.task)
            if claimed is None or (expect_output and not claimed):
                return ActionResult(action.id, "UNKNOWN", reason="collection not confirmed")
        except TaskDisabledException:
            raise
        except (HomeReadError, WaitFailedException, PageNotFoundError, TimeoutError) as exc:
            return ActionResult(action.id, "UNKNOWN", reason=str(exc))
        return ActionResult(action.id, "SUCCESS", 1)
