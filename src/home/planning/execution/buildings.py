"""Bridge feat/home controls to the planner without running either legacy scheduler."""

from collections import Counter
from contextlib import contextmanager
from itertools import product

from ok import WaitFailedException

from src.data.home_orders import BACKPACK_ITEMS, ITEM_RECIPES
from src.data.home_recipes import RECIPES_BY_ID
from src.home.buildings import BUILDING_GRID
from src.home.planner import PARTICLES
from src.home.workshop import Workshop
from src.image.stability import hamming_distance, perceptual_hash

from ..data.recipes import Recipe, RecipeIndex
from ..data.state import MissingFacts
from ..runtime.models import ActionResult
from ..runtime.registry import (
    FARM_ADD_SEEDS,
    HATCH_COLLECT,
    HATCH_INCUBATE,
    HOME_COLLECT,
    PRODUCTION_COLLECT,
    RANCH_COLLECT,
)
from .executors import DailyExecutor, HatchExecutor, OrderExecutor, RanchExecutor, ensure_building_list
from .production_executor import SCAN_SCROLL_TICKS, ProductionExecutor

SCAN_MAX_PAGES = 16


def _scroll_down(nav) -> bool:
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


def catalog():
    """Only index guaranteed backpack outputs with a verifiable ingredient choice."""
    entries = []
    for r in RECIPES_BY_ID.values():
        if not r.buildings or not r.ingredients:
            continue
        for output in r.products:
            item = output.item.item_id
            if output.item.item_type != 3 or item not in BACKPACK_ITEMS:
                continue
            if (r.selectable_quality or any(len(s.options) > 1 for s in r.ingredients)) and ITEM_RECIPES.get(item) != r:
                continue
            choices = []
            for slot in r.ingredients:
                first = slot.options[0]
                if first.item.item_type == 10:
                    choices.append(((PARTICLES, first.count),))
                else:
                    choices.append(
                        tuple(
                            (o.item.item_id, o.count)
                            for o in slot.options
                            if o.item.item_type == 3
                            and o.item.item_id in BACKPACK_ITEMS
                            and (not slot.affects_quality or o.grade == BACKPACK_ITEMS[item].grade)
                        )
                    )
            for variant, options in enumerate(product(*choices)):
                costs = Counter()
                for key, count in options:
                    costs[str(key)] += count
                rid = f"{r.recipe_id}:{variant}"
                if len(r.products) > 1:
                    rid += f":{item}"
                entries.append(
                    Recipe(
                        rid,
                        str(item),
                        dict(costs),
                        tuple(b.value for b in r.buildings),
                        output.count,
                        r.seconds,
                        options,
                    )
                )
    return RecipeIndex(entries)


class HomeReader:
    """Pure read-only home observer for inventory, building slots, and elemental particles."""

    def __init__(self, task, recipes, capacity, production, *, inventory=None, panel=None):
        self.task = task
        self.recipes = recipes
        self.capacity = capacity
        self.production = production
        self.inventory = inventory
        self.panel = panel

    def scan_inventory(self) -> Counter[int]:
        self.production.leave_buildings()
        if self.inventory is None:
            from src.home.inventory import HomeInventory

            self.inventory = HomeInventory(self.task)
        return self.inventory.scan()

    def _read_particles(self, panel, name, particle_recipes, particles):
        if particles is not None or name not in particle_recipes:
            return particles
        rid = particle_recipes[name]
        native = RECIPES_BY_ID[int(rid.split(":")[0])]
        return Workshop(panel).particle_stock(native, float("inf"))

    def scan_buildings(
        self,
        names,
        *,
        particle_recipes=None,
    ) -> tuple[dict[str, tuple[str, ...]], dict[str, int], int | None]:
        from src.data.home_buildings import HomeBuilding
        from src.home.buildings import BuildingNavigator
        from src.home.production import QUEUE_CAPACITY, ProductionPanel
        from src.image.home_buildings import building_row_overlap

        particle_recipes = particle_recipes or {}
        particles = None
        if names and self.panel is None:
            nav = BuildingNavigator(self.task)
            ensure_building_list(nav)
            nav.seek(nav.MAX_SCROLLS + 1, 0)
            self.production.positions.clear()
            slots: dict[str, list[str]] = {name: [] for name in names}
            counts: dict[str, int] = dict.fromkeys(names, 0)
            prev_frame = None
            prev_seen: dict[str, set[tuple[int, int]]] = {name: set() for name in names}
            for page in range(SCAN_MAX_PAGES):
                if page and _scroll_down(nav):
                    break
                frame = nav.list_frame()
                overlap = building_row_overlap(prev_frame, frame) if prev_frame is not None else 0
                if overlap == 3:
                    break
                curr_seen: dict[str, set[tuple[int, int]]] = {name: set() for name in names}
                for name in names:
                    building = HomeBuilding(name)
                    cards = nav.cards(building, frame)
                    for cell in sorted(cards, reverse=True):
                        curr_seen[name].add(cell)
                        mapped_prev = (3 - overlap + cell[0], cell[1]) if overlap > 0 else None
                        if mapped_prev is not None and mapped_prev in prev_seen[name]:
                            continue
                        idx = counts[name]
                        self.production.positions[name, idx] = (page, cell)
                        slots[name].extend(f"{name}#{idx}:{i}" for i in range(QUEUE_CAPACITY))
                        counts[name] += 1
                        if particles is None and name in particle_recipes:
                            nav.open(building, cards[cell])
                            try:
                                panel = ProductionPanel(nav, building)
                                particles = self._read_particles(panel, name, particle_recipes, particles)
                            finally:
                                nav.close()
                            frame = nav.list_frame()
                prev_seen = curr_seen
                prev_frame = frame
            self.production.list_nav = nav
            self.task.log_info(f"Home scan: buildings={counts}, free_slots={slots}")
            return {name: tuple(ids) for name, ids in slots.items() if counts[name]}, counts, particles

        slots_out: dict[str, tuple[str, ...]] = {}
        counts_out: dict[str, int] = {}
        open_fn = self.panel or self.production.open_panel
        for name in names:
            with open_fn(name) as panel:
                _, free = panel.read_queue("planning free slots")
                if type(free) is not int or free < 0:
                    raise MissingFacts(f"invalid slot count: {name}")
                slots_out[name] = tuple(f"{name}#0:{i}" for i in range(free))
                counts_out[name] = 1
                particles = self._read_particles(panel, name, particle_recipes, particles)
        return slots_out, counts_out, particles

    def scan_facilities(self, capacity=None, *, include_particles=True) -> dict:
        cap = self.capacity if capacity is None else capacity
        self.production.leave_buildings()
        particle_recipes: dict[str, str] = {}
        limits = {}
        names = []
        for (name, rid), limit in cap.items():
            recipe = self.recipes.recipes[rid]
            if name not in recipe.buildings:
                raise MissingFacts(f"invalid production facility: {name}")
            if name not in names:
                names.append(name)
            limits[name, rid] = limit
            if str(PARTICLES) in recipe.inputs:
                particle_recipes.setdefault(name, rid)
        slots, building_counts, particles = self.scan_buildings(names, particle_recipes=particle_recipes)
        result = {
            "slots": slots,
            "buildings": building_counts,
            "capacity": limits,
            "unavailable": set(self.recipes.buildings) - slots.keys(),
        }
        if include_particles and particles is not None:
            result["particles"] = particles
        return result

    def observe(self, scope=None) -> dict:
        """Pure read-only observation of bag and enabled facilities."""
        if scope in ("dispatch", "wait"):
            return {"stock": {}}
        stock = {}
        if scope != "facilities":
            counts = self.scan_inventory()
            stock = {str(k): counts.get(k, 0) for k in BACKPACK_ITEMS}
        if scope == "inventory":
            return {"stock": stock}
        facilities = self.scan_facilities(include_particles=scope != "facilities")
        particles = facilities.pop("particles", None)
        if particles is not None and scope != "facilities":
            stock[str(PARTICLES)] = particles
        return {"stock": stock, **facilities}


class BuildingActions:
    def __init__(
        self,
        task,
        recipes,
        capacity,
        *,
        inventory=None,
        board=None,
        hatch=None,
        incubator=None,
        panel=None,
        claim=None,
        ranch_claim=None,
        add_seeds=None,
    ):
        self.task = task
        self.recipes = recipes
        self.capacity = capacity
        self.panel = panel or self.open_panel
        self.claim = claim
        self.production = ProductionExecutor(task, recipes, capacity, panel=panel)
        self.hatch_exec = HatchExecutor(task, collector=hatch, incubator=incubator)
        self.ranch_exec = RanchExecutor(task, claim=ranch_claim)
        self.order_exec = OrderExecutor(task, board=board)
        self.daily_exec = DailyExecutor(task, add_seeds=add_seeds)
        self.reader = HomeReader(task, recipes, capacity, self.production, inventory=inventory, panel=panel)

    @property
    def inventory(self):
        return self.reader.inventory

    @inventory.setter
    def inventory(self, value):
        self.reader.inventory = value

    @property
    def cards(self):
        return self.order_exec.cards

    @cards.setter
    def cards(self, value):
        self.order_exec.cards = value

    @contextmanager
    def open_panel(self, name, *, instance: int | None = None):
        with self.production.open_panel(name, instance=instance) as panel:
            yield panel

    def read_orders(self):
        yield from self.order_exec.read_orders()

    def scan_buildings(self, names, *, particle_recipes=None):
        return self.reader.scan_buildings(names, particle_recipes=particle_recipes)

    def observations(self, scope=None):
        return self.reader.observe(scope)

    def submit_order(self, action):
        return self.order_exec.submit(action)

    def collect_hatch(self, action):
        return self.hatch_exec.collect(action)

    def collect_home(self, action):
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        if self.claim is None:
            from src.home.harvest import claim_home

            self.claim = claim_home
        self.claim(self.task)
        return ActionResult(action.id, "SUCCESS", 1)

    def handlers(self):
        return {
            **{(building, "produce"): self.production.produce for building, _ in self.capacity},
            PRODUCTION_COLLECT: self.production.collect_production,
            HOME_COLLECT: self.collect_home,
            RANCH_COLLECT: self.ranch_exec.collect,
            HATCH_COLLECT: self.hatch_exec.collect,
            HATCH_INCUBATE: self.hatch_exec.incubate,
            FARM_ADD_SEEDS: self.daily_exec.add_seeds,
            ("orders", "submit"): self.order_exec.submit,
        }

    def produce(self, action):
        return self.production.produce(action)
