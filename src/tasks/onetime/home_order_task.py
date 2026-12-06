from collections import Counter
from dataclasses import dataclass, field

from src.core.base_game_task import BaseGameTask
from src.icons import Icons
from src.tasks.home_orders.interface import Card, Detail, Hop, OrderInterface, OrderReadError, QueueSlot, Route
from src.tasks.home_orders.planner import Batch, Recipe, allocate_buildings, plan_orders


@dataclass(frozen=True)
class MaterialLocation:
    card: Card
    parent: tuple[Hop, ...]
    slot: int | None
    detail: Detail


@dataclass
class ExistingQueue:
    route: Route
    slots: list[QueueSlot]
    item: str | None = None  # proved by the stock increase after a partial claim
    other_items: set[str] = field(default_factory=set)


@dataclass
class WorkshopCatalog:
    stock: Counter = field(default_factory=Counter)
    recipes: dict[str, Recipe] = field(default_factory=dict)
    locations: dict[str, MaterialLocation] = field(default_factory=dict)
    routes: dict[tuple[str, str], Route] = field(default_factory=dict)
    queues: dict[str, ExistingQueue] = field(default_factory=dict)
    collected: bool = False

    def remember(self, card, parent, slot, detail):
        self.stock[detail.name] = detail.owned
        old = self.locations.get(detail.name)
        if old is None or len(parent) < len(old.parent):
            self.locations[detail.name] = MaterialLocation(card, parent, slot, detail)


class HomeOrderTask(OrderInterface, BaseGameTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "一键家园订单"
        self.description = "提交家园订单，并在材料充足时安排建筑并行制作。"
        self.icon = Icons.Task
        self.default_config = {"提交普通订单": False}

    def _read_recipe(self, catalog, location):
        item = location.detail.name
        costs = None
        buildings = []
        errors = []
        restore_parent = bool(location.parent)
        for building in location.detail.buildings:
            route = Route(location.card, (*location.parent, Hop(item, building, location.slot)))
            try:
                if restore_parent:
                    self._open_route(Route(location.card, location.parent))
                inputs = self._inspect_workshop_recipe(catalog, location, route)
                if catalog.collected:
                    return
                if costs is None:
                    costs = inputs
                if inputs == costs:
                    buildings.append(building)
                    catalog.routes[item, building] = route
                else:
                    self.log_warning(f"Different recipe for {item} at {building}: {inputs}")
                self._back_to_parent(location.parent)
                restore_parent = False
            except OrderReadError as exc:
                # A second listed building can be inaccessible even when the first works.
                errors.append(f"{building}: {exc}")
                self._board()
                restore_parent = bool(location.parent)
        if not buildings or costs is None:
            raise OrderReadError(" | ".join(errors))
        for error in errors:
            self.log_warning(error)
        catalog.recipes[item] = Recipe(costs, tuple(buildings))

    def _inspect_workshop_recipe(self, catalog, location, route):
        hop = route.hops[-1]
        detail = self._open_item(location.card, location.slot)
        if detail.name != hop.item:
            raise OrderReadError(f"Expected {hop.item}, found {detail.name}")
        frame = self._enter_building(hop.item, hop.building)
        self._inspect_existing(catalog, route, detail.owned, frame)
        inputs = []
        if not catalog.collected:
            for index, part in enumerate(self._unit_ingredients()):
                self.click(part.x, part.y)
                child = self._detail()
                self._close_detail()
                inputs.append((child.name, part.unit_cost(child.owned)))
                catalog.remember(location.card, route.hops, index, child)
        return tuple(inputs)

    def _inspect_existing(self, catalog, route, owned, frame):
        hop = route.hops[-1]
        queue = self._queue(frame)
        if not queue:
            catalog.queues.pop(hop.building, None)
            return
        prior = catalog.queues.get(hop.building)
        if prior and prior.item and len(queue) == 1 and prior.slots[0].total == queue[0].total:
            return
        state = ExistingQueue(route, queue)
        if prior and len(queue) == len(prior.slots) == 1 and queue[0].total == prior.slots[0].total:
            state.other_items.update(prior.other_items)
        catalog.queues[hop.building] = state
        for entry in queue:
            if entry.done == entry.total or (len(queue) == 1 and entry.done > 0):
                credited, remaining = self._collect(entry)
                if not remaining:
                    catalog.collected = True  # another item may also have accrued since its stock was read
                    return
                stock = self._workshop_stock(self.next_frame())
                state.slots = [QueueSlot(entry.y, 0, remaining)]
                if stock == owned + credited:
                    state.item = hop.item
                    catalog.stock[hop.item] = stock
                    self.log_info(f"Resumed {hop.building}: collected {credited} {hop.item}, {remaining} in queue")
                elif stock == owned:
                    self.sleep(0.3)
                    if self._workshop_stock(self.next_frame()) == owned:
                        state.other_items.add(hop.item)
                return

    def _read_catalog(self, cards):
        catalog = WorkshopCatalog()
        orders = []
        errors = []
        for card in cards:
            if card.tier == "normal":
                continue
            try:
                detail = self._open_item(card, None)
                catalog.remember(card, (), None, detail)
                orders.append((card, detail.name, card.total))
                self._close_detail()
            except OrderReadError as exc:
                errors.append(f"{card.title}: {exc}")
                self._board()

        # Discover only recipes whose combined demand exceeds the exact inventory.
        # Resolving one shortage can expose another in a different branch or order.
        inspected = set()
        while True:
            missing = set()
            plan_orders(orders, catalog.stock, catalog.recipes, missing_recipes=missing)
            unknown = sorted(missing - inspected)
            if not unknown:
                break
            for item in unknown:
                inspected.add(item)
                location = catalog.locations[item]
                if location.detail.buildings:
                    try:
                        self._read_recipe(catalog, location)
                    except OrderReadError as exc:
                        errors.append(f"{item}: {exc}")
                        self._board()
                    if catalog.collected:
                        return catalog, orders, errors
        for error in errors:
            self.log_warning(error)
        return catalog, orders, errors

    def _produce(self, catalog, jobs, demand):
        stock = catalog.stock.copy()
        waiting = {}
        routes = {}
        stations = {building for _, building in catalog.routes}
        for building, state in catalog.queues.items():
            if state.item:
                waiting[building] = Batch(building, state.item, state.slots[0].total)
                routes[building] = state.route
            else:
                stations.discard(building)
        for _ in self.loop(24 * 3600, yield_frame=False):
            if not any(jobs.values()) and all(stock[item] >= count for item, count in demand.items()):
                return
            free = stations - waiting.keys()
            for batch in allocate_buildings(jobs, stock, catalog.recipes, free):
                route = catalog.routes[batch.item, batch.building]
                self._open_route(route)
                inputs = catalog.recipes[batch.item].ingredients
                actual = self._start_batch(batch.quantity, inputs)
                waiting[batch.building] = Batch(batch.building, batch.item, actual)
                routes[batch.building] = route
                jobs[batch.item] -= actual
                for material, cost in inputs:
                    stock[material] -= cost * actual
                self.log_info(f"Queued {batch.building}: {batch.item} x{actual}")
            if not waiting:
                raise OrderReadError(f"No building can start the remaining production: {+jobs}")

            collected = False
            for building, batch in list(waiting.items()):
                route = routes[building]
                if self._workshop_names(self.next_frame()) != (building, route.hops[-1].item):
                    self._open_route(route)
                queue = self._queue(self.next_frame())
                if len(queue) != 1 or queue[0].total != batch.quantity:
                    raise OrderReadError(f"Production queue changed at {building} / {batch.item}")
                slot = queue[0]
                if not slot.done:
                    continue
                if slot.done < slot.total:
                    with_output = stock + Counter({batch.item: slot.done})
                    can_deliver = (
                        not any(jobs.values()) and stock[batch.item] < demand[batch.item] <= with_output[batch.item]
                    )
                    if not can_deliver and not allocate_buildings(
                        jobs, with_output, catalog.recipes, stations - waiting.keys()
                    ):
                        continue
                credited, remaining = self._collect(slot)
                stock[batch.item] += credited
                if remaining:
                    waiting[building] = Batch(building, batch.item, remaining)
                else:
                    del waiting[building]
                collected = True
                self.log_info(f"Collected {building}: {batch.item} x{credited}, {remaining} in queue")
            if not collected:
                self.sleep(8)

    def _wait_existing(self, queues):
        """Revisit unidentified work when the first units can identify it, or a slot finishes."""
        for _ in self.loop(24 * 3600, yield_frame=False):
            for building, state in queues.items():
                if self._workshop_names(self.next_frame()) != (building, state.route.hops[-1].item):
                    self._open_route(state.route)
                queue = self._queue(self.next_frame())
                if not queue:
                    return
                for entry in queue:
                    if entry.done == entry.total:
                        self._collect(entry)
                        return
                if len(queue) == 1 and state.slots[0].done == 0 and queue[0].done > 0:
                    return
            self.sleep(12)

    def _submit_cards(self, cards):
        for card in cards:
            if self._submit(card):
                self.submitted += 1
                self.info_set(self.tr("已提交订单"), self.submitted)

    def run(self):
        self.submitted = 0
        self.info_set(self.tr("已提交订单"), 0)
        self._board()
        for _ in self.loop(24 * 3600, yield_frame=False):
            cards = self._scan_board()
            submit_normal = self.config.get("提交普通订单", False)
            ready = [card for card in cards if card.ready and (card.tier != "normal" or submit_normal)]
            if ready:
                self._submit_cards(ready)
                continue
            catalog, orders, errors = self._read_catalog(cards)
            if catalog.collected:
                self._board()
                continue

            # A pre-existing batch may already be making this material. Reconcile its
            # output before scheduling a duplicate; independent orders can still run.
            unknown = {b: state for b, state in catalog.queues.items() if not state.item}
            recipes = {
                item: recipe
                for item, recipe in catalog.recipes.items()
                if any(b not in unknown for b in recipe.buildings)
                and all(b not in unknown or item in unknown[b].other_items for b in recipe.buildings)
            }
            available = catalog.stock.copy()
            for state in catalog.queues.values():
                if state.item:
                    available[state.item] += state.slots[0].total
            missing = set()
            accepted, jobs = plan_orders(orders, available, recipes, missing_recipes=missing)
            for card, item, _ in orders:
                if card not in accepted:
                    self.log_info(f"Deferred {card.title}: {item} x{card.total}, in stock {catalog.stock[item]}")
            if accepted:
                self.log_info(
                    f"Reserved complete orders: {[card.title for card in accepted]}; production: {dict(jobs)}"
                )
                demand = Counter()
                for card, item, quantity in orders:
                    if card in accepted:
                        demand[item] += quantity
                self._produce(catalog, jobs, demand)
                self._board()
                before = self.submitted
                self._submit_cards(accepted)
                if self.submitted == before:
                    raise OrderReadError("Production finished but no reserved order became deliverable")
                continue
            relevant = {
                building: unknown[building]
                for item in missing
                if item in catalog.recipes
                for building in catalog.recipes[item].buildings
                if building in unknown
            }
            if relevant:
                self._wait_existing(relevant)
                self._board()
                continue
            self._board()
            if errors:
                raise OrderReadError(" | ".join(errors))
            self.log_info(f"Home orders finished: delivered {self.submitted}, remaining {len(cards)}")
            return
