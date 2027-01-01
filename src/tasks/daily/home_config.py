"""家园每日界面与任务共用的配置和一次运行的参数快照。"""

from dataclasses import dataclass

from src.data.home_orders import FOOD_PRIORITIES, SALE_PRICES, TERMINAL_RECIPES, output_ids
from src.data.home_recipe_ids import RECIPE_IDS
from src.data.home_seeds import DEFAULT_CROP_RATIOS, SHOP_SEEDS, SeedKind
from src.home.market import MINUTES_PER_DAY
from src.home.terminal import MAX_QUANTITY


def _high_priority(name: str) -> int:
    return next(
        k for k, p in FOOD_PRIORITIES.items() if p == "high" and TERMINAL_RECIPES[k].recipe_id == RECIPE_IDS[name]
    )


_DEFAULT_RECIPES = tuple(_high_priority(name) for name in ("warming_stew", "wheat_and_thigh_layers"))

HOME_DEFAULTS: dict = {
    "自动买种子": False,
    **dict.fromkeys(SHOP_SEEDS, 1000),
    "调整耕作小屋": False,
    "产物比例": DEFAULT_CROP_RATIOS.copy(),
    "家园订单": False,
    "提交普通订单": False,
    "刷新材料不足订单": False,
    "订单黑名单": [],
    "刷新黑名单订单": True,
    "使用元素石炉转换": False,
    "制作": False,
    "出售": False,
    "制作清单": [{"item": item, "reserve": 0} for item in _DEFAULT_RECIPES],
    "出售清单": [{"item": key} for item in _DEFAULT_RECIPES for key in output_ids(item)],
    "仅涨价时出售": True,
    "定时收菜出售": True,
    "提前出售分钟数": 30,
}


def _quantity(value) -> int:
    if type(value) is not int or not 0 <= value <= MAX_QUANTITY:
        raise ValueError(f"Invalid home quantity: {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class HomeSettings:
    limits: dict[str, int]
    ratios: dict[SeedKind, int]
    orders: bool
    ordinary: bool
    refresh_ordinary: bool
    order_blacklist: frozenset[int]
    refresh_blacklist: bool
    kiln: bool
    crafts: tuple[tuple[int, int], ...]
    policy: str | None
    sale_items: tuple[int, ...]
    minutes_before_reset: int | None

    @property
    def sale_plan(self) -> dict[int, str]:
        return dict.fromkeys(self.sale_items, self.policy) if self.policy else {}

    @classmethod
    def read(cls, config):
        values: dict = {**HOME_DEFAULTS, **(config or {})}
        for key, default in HOME_DEFAULTS.items():
            if type(values[key]) is not type(default):
                raise ValueError(f"Invalid home setting: {key}")

        ratios = {}
        if values["调整耕作小屋"]:
            for name in DEFAULT_CROP_RATIOS:
                if ratio := _quantity(values["产物比例"].get(name, 0)):
                    ratios[SHOP_SEEDS[f"{name}种子"]] = ratio
        limits = {name: _quantity(values[name]) for name in SHOP_SEEDS} if values["自动买种子"] else {}
        crafts = {}
        if values["制作"]:
            for row in values["制作清单"]:
                item = row["item"]
                if type(item) is not int or item not in TERMINAL_RECIPES or item in crafts:
                    raise ValueError(f"Invalid daily craft: {item!r}")
                crafts[item] = _quantity(row["reserve"])
        sales = {}
        if values["出售"]:
            for row in values["出售清单"]:
                item = row["item"]
                if type(item) is not int or item not in SALE_PRICES or item in sales:
                    raise ValueError(f"Invalid daily sale: {item!r}")
                sales[item] = None
        minutes = None
        if sales and values["定时收菜出售"]:
            minutes = values["提前出售分钟数"]
            if not 1 <= minutes <= MINUTES_PER_DAY:
                raise ValueError("Invalid daily sale lead time")
        return cls(
            limits,
            ratios,
            values["家园订单"],
            values["提交普通订单"],
            values["提交普通订单"] and values["刷新材料不足订单"],
            frozenset(values["订单黑名单"]),
            values["刷新黑名单订单"],
            values["使用元素石炉转换"],
            tuple(crafts.items()),
            ("increased" if values["仅涨价时出售"] else "always") if sales else None,
            tuple(sales),
            minutes,
        )
