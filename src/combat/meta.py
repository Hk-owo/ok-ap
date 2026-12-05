"""单一内置战斗方案。事件调度器从实机识别到的角色收集轴规则。

自定义调度器可在 user_data/combat/<方案目录>/meta.py 中引用，
例如从同目录的 .rotation 导入 MyScheduler 并设为 scheduler。
"""

from src.combat.event_scheduler import EventDrivenScheduler

META = {
    "name": "默认战斗方案",
    "scheduler": EventDrivenScheduler,
    "chars": (None, None, None),
}
