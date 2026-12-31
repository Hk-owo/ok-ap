"""委托 → 往厄残影。每次只领取一份奖励，确认本次结算后才推进队列。"""

import re
import unicodedata
from dataclasses import dataclass, replace

from ok import find_boxes_by_name

from src.combat import Combat
from src.combat.flash_defense import FlashDefenseSettings
from src.data.page import page_commission, page_login, page_main
from src.data.weekly import WeeklyBoss, WeeklyQueue
from src.gui.weekly_queue_editor import WeeklyQueueEditor
from src.icons import Icons
from src.tasks.onetime.commission_daily_task import (
    BOARD_POWER_BOX,
    CHEST_CLAIM_BOX,
    CHEST_CLAIM_BUTTON,
    CHEST_POWER_BOX,
    COMMISSION_OBJECTIVE_BOX,
    COMMISSION_RETURN_BOX,
    COMMISSION_RETURN_BUTTON,
    COMMISSION_START_BOX,
    COMMISSION_START_BUTTON,
    CommissionTask,
)
from src.tasks.trigger.auto_combat_task import AutoCombatTask

QUEUE_KEY = "周本队列"
HEADER = (14, 4, 440, 92)


@dataclass(frozen=True)
class Resources:
    remaining: int
    power: int


class CommissionWeeklyTask(CommissionTask):
    ensure_main_on_start = False
    suspend_trigger_tasks = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("自动周本")
        self.icon = Icons.Task
        self.description = self.tr(
            "从委托进入往厄残影，沿用游戏内的难度和队伍。请先解锁自动战斗。领取奖励后轮到下一项，挑战失败时保留当前项。"
        )
        self.default_config[QUEUE_KEY] = WeeklyQueue().dump()
        self.config_type[QUEUE_KEY] = {"editor_factory": WeeklyQueueEditor.from_form}

    def _commission_combat(self):
        auto = self.get_task_by_class(AutoCombatTask)
        return Combat(
            self,
            auto_lock_by_default=True,
            flash_settings=auto._flash_settings if auto is not None else FlashDefenseSettings,
        )

    def _boxes(self, frame, bounds):
        left, top, right, bottom = bounds
        box = self.box_of_screen(left / 1920, top / 1080, right / 1920, bottom / 1080)
        return self.ocr(frame=frame, box=box, threshold=0.73)

    def _text(self, frame, bounds):
        value = "".join(b.name for b in self._boxes(frame, bounds))
        return "".join(unicodedata.normalize("NFKC", value).split())

    def _label(self, frame, bounds, key):
        names = self.lang.weekly.matchers_for_all_locales(key)
        hits = find_boxes_by_name(self._boxes(frame, bounds), names)
        return hits[0] if len(hits) == 1 else None

    def _resources(self, frame, *, chest=False):
        # 列表和开箱弹窗的两个数字栏位置不同，周次数只读明确的分数。
        bounds = (1391, 13, 1685, 91) if chest else (1330, 10, 1590, 71)
        count = re.search(r"(?<!\d)([0-3])/3$", self._text(frame, bounds))
        if count is None:
            return None
        power = self._read_power(frame, CHEST_POWER_BOX if chest else BOARD_POWER_BOX)
        return Resources(int(count[1]), power) if power is not None else None

    def _on_commission(self, frame):
        return self._ui_page_appear_in_frame(page_commission, frame) or bool(
            find_boxes_by_name(
                self._boxes(frame, HEADER), self.lang.abyss_survey.matchers_for_all_locales("commission")
            )
        )

    def _cost_matches(self, frame, bounds, boss):
        return re.findall(r"\d+", self._text(frame, bounds)) == [str(boss.cost)]

    def _enter(self, boss: WeeklyBoss) -> Resources | None:
        """卡片、右侧详情、编队页各自重认名称，不能根据点击过哪张卡片决定开战。"""
        key = f"boss_{boss.group}"
        previous = selected = None
        next_input = since = 0.0
        started = False
        for frame in self.loop(120):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            if started and self._game_auto_combat_enabled(frame) is not None:
                return selected
            now = self.active_time()
            if now < next_input:
                continue
            if self._label(frame, HEADER, "title"):
                current = self._resources(frame)
                if not current or previous != current:
                    previous, since = current, now
                    continue
                if now - since < 0.2 or started:
                    continue
                if current.remaining == 0 or current.power < boss.cost:
                    self.log_info(self.tr("本周次数或体力不足，已停止挑战。"))
                    return None
                if self._label(frame, (1344, 195, 1889, 315), key):
                    button = self._label(frame, (1611, 856, 1895, 959), "solo")
                    if not button or not self._cost_matches(frame, (1360, 580, 1880, 656), boss):
                        continue
                    selected = current
                else:
                    button = self._label(frame, (31, 866, 1260, 1030), key)
                    if not button:
                        continue
                self.click(button)
            elif self._label(frame, HEADER, "solo"):
                if selected is None or not self._label(frame, (210, 171, 880, 284), key):
                    continue
                power = self._read_power(frame, BOARD_POWER_BOX)
                if power is None or power < boss.cost or not self._cost_matches(frame, (197, 667, 840, 808), boss):
                    continue
                button = self.find_button(
                    self.box_of_screen(*COMMISSION_START_BOX), frame=frame, thresholds=COMMISSION_START_BUTTON
                )
                if not button or not self._label(frame, (1370, 886, 1790, 990), "start"):
                    continue
                started = True
                self.click(button)
            elif started:
                continue
            elif self._on_commission(frame):
                # 上次停留在星协集会时先切回地区委托。
                button = self._label(frame, (1450, 440, 1820, 647), "title")
                if not button:
                    button = self._label(frame, (655, 980, 946, 1075), "region")
                if not button:
                    continue
                self.click(button)
            elif self._ui_page_appear_in_frame(page_main, frame):
                self.send_key("f4")
            elif self._ui_page_appear_in_frame(page_login, frame):
                self.ensure_main()
            else:
                previous = None
                continue
            previous = None
            next_input = self.active_time() + (2.5 if started else 1.2)

    def _failed(self, frame):
        # 两个单词之间有装饰环，OCR 有时会多读一个右括号。
        title = re.sub("[^A-Z]", "", self._text(frame, (602, 219, 1330, 400)).upper())
        return title in self.lang.weekly.matchers_for_all_locales("failed")

    def _result_button(self, frame, boss):
        button = self.find_button(
            self.box_of_screen(*COMMISSION_RETURN_BOX), frame=frame, thresholds=COMMISSION_RETURN_BUTTON
        )
        if not button or self.lang.abyss.results not in self._text(frame, (1054, 103, 1526, 218)).upper():
            return None
        stage = self._text(frame, (1513, 128, 1900, 211))
        if not any(stage.startswith(name) for name in self.lang.weekly.matchers_for_all_locales(f"boss_{boss.group}")):
            return None
        if not self._label(frame, (1060, 411, 1402, 471), "rewards"):
            return None
        exits = self.lang.navigation.matchers_for_all_locales("panel_exit")
        return button if find_boxes_by_name(self._boxes(frame, (1114, 872, 1425, 997)), exits) else None

    def _claim(self, frame, boss, before):
        button = self.find_button(self.box_of_screen(*CHEST_CLAIM_BOX), frame=frame, thresholds=CHEST_CLAIM_BUTTON)
        if not button or not self._label(frame, (1243, 693, 1560, 803), "claim"):
            return None
        current = self._resources(frame, chest=True)
        if not current or not current.remaining or current.remaining != before.remaining or current.power < boss.cost:
            return None
        if not self._cost_matches(frame, (398, 355, 1533, 461), boss):
            return None
        return current, button

    def _settle(self, queue: WeeklyQueue, before: Resources) -> WeeklyQueue:
        """见到宝箱目标后才开托管。周本没有每日委托的倍数菜单。"""
        boss = queue.current
        following = queue.advance()
        submitted = None
        auto = settled = changed = pending = False
        next_input = 0.0
        reward = self.lang.commission.matchers_for_all_locales("reward_objective")
        for frame in self.loop(180, raise_if_time_out=False):
            if frame is None:
                continue
            if self.is_loading_screen(frame):
                changed |= submitted is not None
                continue
            if pending:
                if button := self._result_button(frame, boss):
                    if not settled:
                        settled = True
                        self.config[QUEUE_KEY] = following.dump()
                        self.log_info(self.tr("已领取{boss}的周本奖励。").format(boss=self.tr(boss.name)))
                    if self.active_time() >= next_input:
                        self.click(button)
                        next_input = self.active_time() + 1.2
                    continue
                if self._label(frame, HEADER, "title"):
                    after = self._resources(frame)
                    if after and after.remaining == before.remaining - 1:
                        if not settled:
                            self.config[QUEUE_KEY] = following.dump()
                        return following
                    changed = True
                if changed or settled:
                    continue
            enabled = self._game_auto_combat_enabled(frame) if submitted is None else None
            if enabled is None:
                claim = self._claim(frame, boss, before)
                if submitted is not None and (claim is None or claim[0] != submitted):
                    # 弹窗消失或计数、体力发生变化都可能是已扣费，之后只看结算和周次数。
                    changed = True
                    continue
                if not claim or self.active_time() < next_input:
                    continue
                submitted, button = claim
            elif not enabled:
                if auto or self.active_time() < next_input:
                    continue
                objective = self.ocr(frame=frame, box=self.box_of_screen(*COMMISSION_OBJECTIVE_BOX))
                if not find_boxes_by_name(objective, reward):
                    continue
            # 游戏可能直接自动领取，必须在开托管前记录本次待核对的奖励。
            if not pending:
                self.config[QUEUE_KEY] = replace(queue, pending=before.remaining).dump()
                pending = True
            if enabled is None:
                self.click(button)
                next_input = self.active_time() + 2.0
            elif enabled:
                auto = True
            else:
                self.send_key("f1")
                next_input = self.active_time() + 1.5
        raise TimeoutError(self.tr("未能核实周本结算或剩余次数，已停止挑战。"))

    def _leave(self):
        next_input = 0.0
        for frame in self.loop(90):
            if frame is None or self.is_loading_screen(frame):
                continue
            if self._ui_page_appear_in_frame(page_main, frame):
                return
            if self.active_time() < next_input:
                continue
            if self._failed(frame):
                exits = self.lang.abyss.matchers_for_all_locales("exit_challenge")
                buttons = find_boxes_by_name(self._boxes(frame, (550, 740, 954, 856)), exits)
                if len(buttons) != 1:
                    continue
                self.click(buttons[0])
            elif self._label(frame, HEADER, "title") or self._on_commission(frame):
                self.send_key("esc")
            else:
                continue
            next_input = self.active_time() + 1.2

    def run(self):
        queue = WeeklyQueue.load(self.config[QUEUE_KEY])
        if not queue.groups:
            self.log_info(self.tr("周本队列为空。"))
            return
        if queue.pending:
            self.log_info(self.tr("请核对上次领奖结果，再点选下次挑战的周本。"))
            return
        for _ in self.loop(3600, yield_frame=False):
            boss = queue.current
            self.info_set(self.tr("下次挑战"), self.tr(boss.name))
            before = self._enter(boss)
            if before is None:
                break
            if not self._fight_commission(failed=self._failed):
                self.log_info(self.tr("{boss}挑战失败，下次仍挑战该周本。").format(boss=self.tr(boss.name)))
                break
            queue = self._settle(queue, before)
        self._leave()
