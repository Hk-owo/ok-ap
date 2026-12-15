"""Bridge feat/home controls to the planner without running either legacy scheduler."""

from collections import Counter
from contextlib import contextmanager
from itertools import product

from src.data.home_orders import BACKPACK_ITEMS, ORDER_RECIPES
from src.data.home_recipes import RECIPES_BY_ID
from src.home.data.recipes import Recipe, RecipeIndex
from src.home.data.state import MissingFacts
from src.home.planning.models import ActionResult, Demand


def catalog():
    """Only index guaranteed backpack outputs with a verifiable ingredient choice."""
    entries = []
    for r in RECIPES_BY_ID.values():
        if len(r.products) != 1 or r.selectable_quality or not r.buildings or not r.ingredients:
            continue
        output = r.products[0]
        if output.item.item_type != 3 or output.item.item_id not in BACKPACK_ITEMS:
            continue
        if any(len(slot.options) != 1 for slot in r.ingredients) and ORDER_RECIPES.get(output.item.item_id) != r:
            continue
        for variant, options in enumerate(product(*(slot.options for slot in r.ingredients))):
            if any(o.item.item_type != 3 or o.item.item_id not in BACKPACK_ITEMS for o in options):
                continue
            costs = Counter()
            for option in options:
                costs[str(option.item.item_id)] += option.count
            entries.append(
                Recipe(
                    f"{r.recipe_id}:{variant}",
                    str(output.item.item_id),
                    dict(costs),
                    tuple(b.value for b in r.buildings),
                    output.count,
                )
            )
    return RecipeIndex(entries)


class BuildingActions:
    def __init__(self, task, recipes, capacity, *, inventory=None, board=None, hatch=None, panel=None):
        self.task = task
        self.recipes = recipes
        self.capacity = capacity
        self.inventory = inventory
        self.board = board
        self.hatch = hatch
        self.panel = panel or self.open_panel
        self.cards = {}

    @contextmanager
    def open_panel(self, name):
        from src.data.home_buildings import HomeBuilding
        from src.home.buildings import BuildingNavigator
        from src.home.production import ProductionPanel

        nav = BuildingNavigator(self.task)
        building = HomeBuilding(name)
        nav.ensure_list()
        for page in range(nav.MAX_SCROLLS):
            if page and nav.scroll(down=True):
                break
            targets = nav.cards(building, nav.list_frame())
            if targets:
                nav.open(building, next(iter(targets.values())))
                try:
                    yield ProductionPanel(nav, building)
                finally:
                    nav.close()
                return
        raise MissingFacts(f"building not located: {name}")

    def read_orders(self):
        if self.board is None:
            from src.home.orders.board import OrderBoard

            self.board = OrderBoard(self.task)
        for i, (_, card, order) in enumerate(self.board.planning_cards()):
            key = f"order_{i}"
            self.cards[key] = (card.tier, order)
            yield key, Demand(key, str(order.item), order.quantity, "order")

    def observations(self, scope=None):
        """Read the bag and just the enabled facilities. Limits are in output units."""
        if self.inventory is None:
            from src.home.inventory import HomeInventory

            self.inventory = HomeInventory(self.task)
        counts = self.inventory.scan()
        stock = {str(k): counts.get(k, 0) for k in BACKPACK_ITEMS}
        slots = {}
        limits = {}
        for (name, rid), limit in self.capacity.items():
            recipe = self.recipes.recipes[rid]
            if name not in recipe.buildings:
                raise MissingFacts(f"invalid production facility: {name}")
            if name not in slots:
                with self.panel(name) as panel:
                    _, free = panel.wait_queue("planning free slots")
                    if type(free) is not int or free < 0:
                        raise MissingFacts(f"invalid slot count: {name}")
                    slots[name] = tuple(f"{name}:{i}" for i in range(free))
            limits[name, rid] = limit
        return {
            "stock": stock,
            "slots": slots,
            "capacity": limits,
            "unavailable": set(self.recipes.buildings) - slots.keys(),
        }

    def __call__(self, action):
        if action.blocked:
            raise ValueError("deferred action cannot execute")
        p = action.params
        if action.behavior == "produce":
            return self.produce(action)
        if action.behavior == "submit":
            tier, order = self.cards[action.shares[0].demand]
            if str(order.item) != p["item"] or order.quantity != p["quantity"]:
                raise ValueError("order changed")
            if self.board is None:
                raise ValueError("order board not initialized")
            if self.board.submit_planned(tier, order):
                return ActionResult(action.id, "SUCCESS", order.quantity)
            return ActionResult(action.id, "FAILED", reason="card not ready")
        if (action.module, action.behavior) == ("hatch", "collect"):
            if self.hatch is None:
                from src.home.hatch import HatchCollector

                self.hatch = HatchCollector(self.task)
            self.hatch.run()
            return ActionResult(action.id, "SUCCESS", 1)
        raise ValueError("unsupported home action")

    def produce(self, action):
        p = action.params
        recipe = self.recipes.recipes[p["recipe"]]
        native = RECIPES_BY_ID[int(recipe.id.split(":")[0])]
        requested = p["quantity"]
        if requested % recipe.output or requested > self.capacity[action.module, recipe.id]:
            raise ValueError("invalid batch size")
        try:
            with self.panel(action.module) as panel:
                runs = requested // recipe.output
                if any(len(slot.options) > 1 for slot in native.ingredients):
                    from src.home.orders.planner import Batch
                    from src.home.orders.workshop import OrderWorkshop

                    job = Batch(int(recipe.item), runs, tuple((int(k), v) for k, v in recipe.inputs.items()))
                    running = OrderWorkshop(panel).enqueue(job)
                    if running is None:
                        return ActionResult(action.id, "FAILED", reason="queue occupied")
                    actual = running.batch.quantity
                else:
                    frame, free = panel.wait_queue("planning free slots")
                    if not free:
                        return ActionResult(action.id, "FAILED", reason="queue occupied")
                    panel.open_recipe(frame, native)
                    actual = panel.start_batch(native, runs, quantity_mode="direct", expected_free=free).quantity
        except Exception as exc:
            from src.home.production import BatchUnconfirmed, InsufficientMaterials

            if isinstance(exc, BatchUnconfirmed):
                return ActionResult(action.id, "UNKNOWN", reason=str(exc))
            if isinstance(exc, InsufficientMaterials):
                return ActionResult(action.id, "FAILED", reason=str(exc))
            raise
        confirmed = actual * recipe.output
        return ActionResult(action.id, "SUCCESS" if requested == confirmed else "PARTIAL", confirmed)


def run_production_plan(task, account, capacity, *, plan_ids=(), orders=False, **options):
    """Opt-in entry for an existing home task. Does not replace its normal run method."""
    from src.home.planning.engine import run_home

    index = catalog()
    actions = BuildingActions(task, index, capacity)
    return run_home(
        task,
        account,
        actions.observations,
        index,
        actions,
        plan_ids=plan_ids,
        read_orders=actions.read_orders if orders else None,
        **options,
    )
