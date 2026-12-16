"""逐行检查家园孵化柱并领取已孵化的奇波。"""

from src.core.base_game_task import BaseGameTask
from src.home.hatch import HatchCollector
from src.icons import Icons


class HomeHatchTask(BaseGameTask):
    uses_home = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visible = False
        self.name = "自动孵化"
        self.description = "目前仅支持收取"
        self.icon = Icons.Task

    def run(self) -> None:
        HatchCollector(self).run()
