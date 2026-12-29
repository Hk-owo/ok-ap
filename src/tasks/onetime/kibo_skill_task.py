"""Survey Kibo skills by repeating the first room of the Abyss."""

from src.core.base_game_task import BaseGameTask
from src.icons import Icons
from src.image import kibo_survey as kb
from src.tasks.kibo_abyss import AbyssSurvey


class KiboSkillTask(BaseGameTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "奇波技能调查"
        self.icon = Icons.Task
        self.description = self.tr(
            "仅简中服。请预留一支空白小队，在日渡尘影的塑流 IV 重开首间，调查奇波技能并领取图鉴奖励。"
        )
        self.default_config.update({"调查备用小队": 9, "每日调查分钟": 20, "调查次数档位": "15"})
        self.config_description["每日调查分钟"] = "设为 0 时不限每日调查时长。"
        self.config_type = {
            "每日调查分钟": {"min": 0, "max": 24 * 60, "step": 5},
            "调查备用小队": {"min": 5, "max": 10, "step": 1},
            "调查次数档位": {"type": "drop_down", "options": [str(n) for n in kb.TIERS]},
        }

    def run(self):
        casts = AbyssSurvey(self).run(
            self.config_int("调查备用小队", 9),
            self.config_int("每日调查分钟", 20),
            int(self.config_str("调查次数档位", "15")),
        )
        self.log_info(f"Survey | {casts} verified casts")
