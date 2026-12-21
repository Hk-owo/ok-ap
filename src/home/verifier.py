"""Batch backpack tab verifier uniting harvest collection, regular tabs, particles, and equipment slots."""

from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_tabs import REGULAR_TABS, TabKey, equip_tab_key
from src.home.harvest import claim_home
from src.home.inventory import HomeInventory


@dataclass(frozen=True, slots=True)
class TabScanResult:
    tabs: frozenset[TabKey]
    bag_counts: Counter[int]
    equip_counts: dict[int, int]
    full_regular: bool = False


class HomeVerifier:
    """Read only the requested backpack tabs (ingredients + outputs) in a single visit."""

    def __init__(self, task):
        self.task = task

    def claim(self) -> None:
        """Collect ready home output without scanning the backpack."""
        claim_home(self.task)

    def verify_tabs(
        self,
        tabs: Iterable[TabKey],
        *,
        equip_ids: Collection[int] = (),
        claim: bool = True,
    ) -> TabScanResult:
        equip_targets = [EQUIPMENT_TARGETS_BY_ID[eid] for eid in dict.fromkeys(equip_ids)]
        equip_tabs = {equip_tab_key(target.item.item_id) for target in equip_targets}
        requested = {tab for tab in tabs if tab[0] == "bag"} | equip_tabs
        if not requested:
            return TabScanResult(frozenset(), Counter(), {}, full_regular=False)
        if claim:
            claim_home(self.task)
        bag_counts, equip_counts = HomeInventory(self.task).scan_tabs(requested, equip_targets=equip_targets)
        return TabScanResult(
            tabs=frozenset(requested),
            bag_counts=bag_counts,
            equip_counts=equip_counts,
            full_regular=(requested >= REGULAR_TABS),
        )

    def scan_full_regular(self, *, claim: bool = True) -> TabScanResult:
        if claim:
            claim_home(self.task)
        counts = HomeInventory(self.task).scan()
        return TabScanResult(
            tabs=REGULAR_TABS,
            bag_counts=counts,
            equip_counts={},
            full_regular=True,
        )
