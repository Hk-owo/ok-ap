"""耕作小屋选种。只根据一次库存快照规划，不依赖游戏或具体坐标。"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from src.data.home_orders import BACKPACK_ITEMS
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SLOT_COUNT, SeedKind, SeedStack


@dataclass(frozen=True, slots=True)
class AllGrades:
    kind: SeedKind


@dataclass(frozen=True, slots=True)
class MostAbundant:
    kind: SeedKind


@dataclass(frozen=True, slots=True)
class LeastProduct:
    """按种类比较常规产物总数，或传具体种子 ID 比较同星产物。"""

    candidates: tuple[SeedKind | int, ...]

    def __init__(self, candidates: Iterable[SeedKind | int]):
        choices = tuple(dict.fromkeys(candidates))
        if not choices:
            raise ValueError("At least one seed candidate is required")
        object.__setattr__(self, "candidates", choices)

    def groups(self) -> Iterable[tuple[int, ...]]:
        for candidate in self.candidates:
            if isinstance(candidate, SeedKind):
                ids = tuple(k for k in SEED_PRODUCTS if SEED_KINDS[k] is candidate)
            else:
                ids = (candidate,) if candidate in SEED_PRODUCTS else ()
            if not ids:
                raise ValueError(f"Seed has no single crop product: {candidate}")
            yield ids


type SeedTarget = int | AllGrades | MostAbundant | LeastProduct


def requested_products(targets: Iterable[SeedTarget]) -> set[int]:
    """合并所有选种条件需要的产物，与种子共用一次素材页扫描。"""
    return {
        SEED_PRODUCTS[key]
        for target in targets
        if isinstance(target, LeastProduct)
        for group in target.groups()
        for key in group
    }


@dataclass(frozen=True, slots=True)
class SeedPlan:
    required: frozenset[int]
    withdraw: tuple[int, ...]
    deposit: tuple[int, ...]
    refill: tuple[int, ...]  # 最后用一次「一键添加」处理的堆叠


@dataclass(frozen=True, slots=True)
class SeedStock:
    slots: tuple[SeedStack | None, ...]
    bag: tuple[SeedStack, ...]
    products: Mapping[int, int] = field(default_factory=dict)

    def __post_init__(self):
        if len(self.slots) != SLOT_COUNT:
            raise ValueError(f"Expected {SLOT_COUNT} seed slots")
        for group in (self.slots, self.bag):
            items = [s.item_id for s in group if s is not None]
            if len(set(items)) != len(items):
                raise ValueError("Duplicate seed stack in storage or backpack")

    @property
    def stored(self) -> frozenset[int]:
        return frozenset(s.item_id for s in self.slots if s is not None)

    def _select(self, targets: Iterable[SeedTarget]) -> frozenset[int]:
        stored = self.stored
        totals: Counter[int] = Counter()
        for stack in (*self.slots, *self.bag):
            if stack is not None:
                totals[stack.item_id] += stack.count

        def most(keys: Iterable[int]) -> int:
            return max(keys, key=lambda k: (totals[k], k in stored, BACKPACK_ITEMS[k].grade))

        def product_count(keys: tuple[int, ...]) -> int:
            # 缺少扫描结果和确认库存为零是两种状态。
            try:
                return sum(self.products[SEED_PRODUCTS[k]] for k in keys)
            except KeyError as exc:
                raise ValueError(f"Product was not scanned: {exc.args[0]}") from None

        required = set()
        for target in targets:
            if isinstance(target, int):
                if target not in totals:
                    raise ValueError(f"Seed unavailable: {target}")
                required.add(target)
            elif isinstance(target, (AllGrades, MostAbundant)):
                candidates = [key for key in totals if SEED_KINDS[key] is target.kind]
                if not candidates:
                    raise ValueError(f"No seeds available for {target.kind}")
                if isinstance(target, AllGrades):
                    required.update(candidates)
                else:
                    required.add(most(candidates))
            elif isinstance(target, LeastProduct):
                groups = [group for group in target.groups() if any(k in totals for k in group)]
                if not groups:
                    raise ValueError("None of the candidate seeds are available")
                chosen = min(groups, key=product_count)
                required.add(most(k for k in chosen if k in totals))
            else:
                raise TypeError(f"Unknown seed target: {target!r}")
        return frozenset(required)

    def least_product(self, candidates: Iterable[SeedKind | int]) -> int:
        """返回产物最少且有种子的候选 ID。产物相同时优先靠前的候选。"""
        (item,) = self._select([LeastProduct(candidates)])
        return item

    def daily_targets(self, fixed: Iterable[SeedKind], fillers: Iterable[SeedKind]) -> tuple[int, ...]:
        """固定种类占用全部现有星级。补位每轮每种取一档，无库存的档位直接略过。"""
        fixed = tuple(dict.fromkeys(fixed))
        fillers = tuple(dict.fromkeys(fillers))
        if len(fixed) > 2 or set(fixed).intersection(fillers):
            raise ValueError("Invalid daily seed groups")
        totals = Counter()
        for stack in (*self.slots, *self.bag):
            if stack:
                totals[stack.item_id] += stack.count
        chosen = [key for key in totals if SEED_KINDS[key] in fixed]
        if not fillers:
            return tuple(chosen)
        stored = self.stored
        ranked = []
        for group in LeastProduct(fillers).groups():
            grades = [k for k in group if k in totals]
            if not grades:
                continue
            grades.sort(key=lambda k: (totals[k], k in stored, BACKPACK_ITEMS[k].grade), reverse=True)
            count = sum(self.products[SEED_PRODUCTS[k]] for k in group)
            ranked.append((count, grades))
        ranked.sort(key=lambda row: row[0])
        for index in range(max((len(grades) for _, grades in ranked), default=0)):
            chosen.extend(grades[index] for _, grades in ranked if index < len(grades))
            if len(chosen) >= SLOT_COUNT:
                break
        return tuple(chosen[:SLOT_COUNT])

    def plan(self, targets: Iterable[SeedTarget], *, exact: bool = False) -> SeedPlan:
        """先下架、再按横栏顺序上架。十二格确定后，已有种子的余量可一次补齐。"""
        stored = self.stored
        required = self._select(targets)
        if len(required) > SLOT_COUNT:
            raise ValueError(f"{len(required)} seeds require more than {SLOT_COUNT} slots")
        if exact and not required:
            raise ValueError("An exact seed selection must not be empty")

        extra = tuple(s.item_id for s in reversed(self.slots) if s and s.item_id not in required)
        remove = len(extra) if exact else max(0, len(stored | required) - SLOT_COUNT)
        withdraw = extra[:remove]
        final = (stored - set(withdraw)) | required
        bag = tuple(s.item_id for s in self.bag)
        if required and len(final) == SLOT_COUNT:
            # 还有空格且背包混有其他种子时，先点选缺少的种子，防止一键添加选错。
            manual = required - stored if withdraw or not final.issuperset(bag) else frozenset()
            deposit = tuple(k for k in bag if k in manual)
            # 会满仓时，新种子只放一颗占格，余量和已有种子一起补，省掉逐个 MAX。
            refill = tuple(
                s.item_id for s in self.bag if s.item_id in final and (s.item_id not in manual or s.count > 1)
            )
        else:
            deposit = tuple(k for k in bag if k in required)
            refill = ()
        return SeedPlan(required, withdraw, deposit, refill)
