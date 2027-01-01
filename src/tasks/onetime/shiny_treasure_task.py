"""闪亮奇珍独立采购入口。"""

from src.core.base_game_task import BaseGameTask
from src.home.shiny_treasure import ShinyTreasureShop
from src.icons import Icons


class ShinyTreasureTask(BaseGameTask):
    uses_home = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "闪亮奇珍"
        self.description = "按最大数量购买角色养成和奇波养成的折扣商品，星结卡只买幻彩"
        self.icon = Icons.Task
        for page, key in ShinyTreasureShop.SWITCHES.items():
            self.default_config[key] = page != ShinyTreasureShop.GIFT
        self.default_config["购买奇波蛋"] = False
        self.config_type["购买奇波养成"] = {"sub_configs": {True: ["购买奇波蛋"]}}
        self.default_config.update(dict.fromkeys(ShinyTreasureShop.GIFTS, False))
        self.config_type["购买礼物"] = {"sub_configs": {True: list(ShinyTreasureShop.GIFTS)}}

    def run(self):
        ShinyTreasureShop(self).run()
