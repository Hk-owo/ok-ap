"""委托 → 星协集会 → 危机讨伐。按两类钥石各自循环，开箱时选择可领取的最高倍数。"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Never

from ok import find_boxes_by_name

from src.combat import CharDeadException, Combat
from src.combat.flash_defense import FlashDefenseSettings
from src.core.detector.ocr_detector import OcrPoll, restore_ocr_slash
from src.data.crisis_raid import LEVELS, RAIDS, Raid, RaidPlan, choices
from src.data.page import page_login, page_main
from src.gui.crisis_raid_editor import CrisisRaidEditor
from src.icons import Icons
from src.image.crisis_raid import difficulty_rows, key_matches, stage_rows
from src.tasks.crisis_navigation import RaidNavigator
from src.tasks.onetime.commission_daily_task import (
    CHEST_CLAIM_BOX,
    CHEST_CLAIM_BUTTON,
    COMMISSION_START_BOX,
    COMMISSION_START_BUTTON,
    HEADER,
    CommissionTask,
)
from src.tasks.trigger.auto_combat_task import AutoCombatTask

PLAN_KEY = "讨伐目标"
BOARD_KEYS = (1350, 12, 1730, 79)
# 左侧的评级分数和标题挨得很近，720p 下末位数字会和副本名连在一起。
BOARD_TITLE = (1210, 194, 1698, 301)
TEAM_KEYS = (1432, 11, 1827, 87)
CHEST_KEYS = (1488, 11, 1910, 94)
AUTO_POLL_INTERVAL = 1.0
SETTLE_POLL_INTERVAL = 0.5


class CrisisRaidFailed(RuntimeError):
    """已确认挑战失败且安全返回了主界面。"""


@dataclass(frozen=True)
class KeyStock:
    surprise: int
    regular: int

    def count(self, raid: Raid) -> int:
        return self.surprise if raid.surprise else self.regular


def _name(text: str) -> str:
    # 标题里有省略号、全角标点，OCR 常将它们拆分或省略。正文仍须完整相等。
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


class CrisisRaidBase(CommissionTask):
    """刷奖励与刷评分共用的选关、编队、调查点与战斗流程。"""

    ensure_main_on_start = False
    suspend_trigger_tasks = True

    def _board_open(self, frame):
        return self._label(frame, HEADER, "title", module=self.lang.crisis_raid)

    def _keys(self, frame, bounds) -> KeyStock | None:
        # 上限不同，须同时读到从左至右的两栏。不能把识别失败当成耗尽。
        boxes = sorted(self._boxes(frame, bounds), key=lambda box: box.x)
        values = []
        for box in boxes:
            text = unicodedata.normalize("NFKC", box.name).replace(" ", "")
            denom = 5 if not values else 10
            match = re.fullmatch(rf"(\d{{1,2}})/{denom}", restore_ocr_slash(text, denom))
            if match:
                values.append(int(match[1]))
        return KeyStock(*values) if len(values) == 2 else None

    def _names(self, raid):
        names = self.lang.crisis_raid.matchers_for_all_locales(f"stage_{raid.id}")
        return {_name(s) for s in names if isinstance(s, str)}

    def _has_name(self, frame, bounds, raid):
        names = self._names(raid)
        return any(_name(b.name) in names for b in self._boxes(frame, bounds))

    def _board_level(self, frame):
        digits = re.findall(r"\d+", self._text(frame, (302, 106, 804, 162)))
        return next((d for d, level in LEVELS.items() if digits == [str(level)]), None)

    def _change_level(self, frame, target):
        levels = difficulty_rows(frame, self._board_level(frame))
        if target in levels:
            self.click_relative(0.05, levels[target] / 1080, down_time=0.07)
        elif levels:
            self._scroll(0.05, toward_top=target < min(levels))

    def _scroll(self, x, *, toward_top):
        start, end = (0.34, 0.65) if toward_top else (0.65, 0.34)
        self.long_press_drag((x, start), (x, end), hold=0.12, duration=0.4)

    def _row_names(self, frame, rows):
        boxes = [
            self.box_of_screen(left / 1920, top / 1080, right / 1920, bottom / 1080)
            for left, top, right, bottom in (row.name_box for row in rows)
        ]
        return self.ocr_batch(boxes, frame=frame, threshold=0.73)

    def _list_target(self, frame, raid):
        """返回已定位的行、是否可确认惊喜缺席、需要滚动的方向。"""
        rows = stage_rows(frame)
        if not rows:
            return None, False, None
        at_top = abs(rows[0].y - 206) <= 3
        if raid.surprise and not at_top:
            return None, False, True
        texts = self._row_names(frame, rows)
        names = self._names(raid)
        for row, box in zip(rows, texts, strict=True):
            if row.surprise == raid.surprise and box and _name(box.name) in names:
                return row.y, False, None
        if raid.surprise:
            # 惊喜只在顶部。逐一核实彩标行是其他惊喜，并看到第一个常驻名称才允许跳过。
            for row, box in zip(rows, texts, strict=True):
                if not box or not any(
                    _name(box.name) in self._names(other)
                    for other in choices(raid.difficulty, row.surprise)
                    if other != raid
                ):
                    break
                if not row.surprise:
                    return None, True, None
        elif len(rows) >= 10:
            # Ⅵ 级同时出现两项惊喜时，最后一个常驻在下方。若从列表中途开始则先回顶。
            return None, False, not at_top
        return None, False, None

    def _team_ready(self, frame, raid, before):
        if not self._label(frame, HEADER, "solo") or not self._has_name(frame, (217, 166, 895, 300), raid):
            return None
        if re.findall(r"\d+", self._text(frame, (220, 568, 845, 636))) != [str(raid.level)]:
            return None
        if self._keys(frame, TEAM_KEYS) != before or not key_matches(frame, raid.surprise, chest=False):
            return None
        cost_box = self.box_of_screen(525 / 1920, 725 / 1080, 557 / 1920, 766 / 1080)
        (cost,) = self.ocr_batch([cost_box], frame=frame, threshold=0.73)
        if not cost or cost.name != str(raid.cost) or not self._label(frame, (1355, 878, 1804, 990), "start"):
            return None
        return self.find_button(
            self.box_of_screen(*COMMISSION_START_BOX), frame=frame, thresholds=COMMISSION_START_BUTTON
        )

    def _open_menu(self, frame):
        if self._on_commission(frame):
            button = self._label(frame, (1140, 714, 1450, 848), "title", module=self.lang.crisis_raid)
            if not button:
                button = self._label(frame, (1000, 989, 1230, 1072), "gather", module=self.lang.abyss_survey)
            if button:
                self.click(button)
                return True
        elif self._ui_page_appear_in_frame(page_main, frame):
            self.send_key("f4")
            return True
        elif self._ui_page_appear_in_frame(page_login, frame):
            self.ensure_main()
            return True
        return False

    def _prepare(self, raid: Raid, *, require_keys=True) -> KeyStock | None:
        """在两张新帧上确认等级、余额和列表，点进编队后再核对一次。"""
        previous = selected = None
        next_input = since = 0.0
        poll = OcrPoll()
        for frame in self.loop(120):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            now = self.active_time()
            if now < next_input or not poll.due(now):
                continue
            if selected and self._team_ready(frame, raid, selected):
                return selected
            if not self._board_open(frame):
                previous = None
                if self._open_menu(frame):
                    next_input = self.active_time() + 1.2
                continue

            level = self._board_level(frame)
            stock = self._keys(frame, BOARD_KEYS)
            if not level or not stock:
                previous = None
                continue
            insufficient = require_keys and stock.count(raid) < raid.cost
            target = level == raid.difficulty and not insufficient
            row, absent, scroll_up = self._list_target(frame, raid) if target else (None, False, None)
            observation = (level, stock, row, absent, scroll_up)
            if observation != previous:
                previous, since = observation, now
                continue
            if now - since < 0.25:
                continue
            if insufficient:
                self.log_info(self.tr("「{stage}」对应的钥石不足。").format(stage=self.tr(raid.name)))
                return None
            if level != raid.difficulty:
                self._change_level(frame, raid.difficulty)
            elif absent:
                self.log_info(self.tr("惊喜副本「{stage}」未出现，已跳过。").format(stage=self.tr(raid.name)))
                return None
            elif scroll_up is not None:
                self._scroll(0.32, toward_top=scroll_up)
            elif not row:
                continue
            elif not self._has_name(frame, BOARD_TITLE, raid):
                self.click_relative(0.23, row / 1080, down_time=0.07)
            elif button := self._label(frame, (1385, 824, 1659, 938), "solo"):
                selected = stock
                self.click(button)
            else:
                continue
            previous = None
            next_input = self.active_time() + 1.1

    def _start(self, raid, before):
        submitted = loading = False
        next_input = 0.0
        poll = OcrPoll()
        for frame in self.loop(120):
            if frame is None:
                continue
            if self.is_loading_screen(frame):
                loading |= submitted
                continue
            if not poll.due(self.active_time()):
                continue
            if submitted and (self._phase(frame) or self._failed(frame)):
                return
            if loading or self.active_time() < next_input:
                continue
            if button := self._team_ready(frame, raid, before):
                submitted = True
                self.click(button)
                poll.reset()
                next_input = self.active_time() + 2.5

    def _phase(self, frame):
        # 标题和目标行相邻，一次读完。标题末尾的装饰十字有时会被读成加号。
        lines = self._boxes(frame, (10, 78, 520, 166))
        titles = self.lang.crisis_raid.matchers_for_all_locales("target")
        if not any(b.name.rstrip("+＋") in titles for b in lines):
            return None
        for phase, key in (("reward", "reward_objective"), ("travel", "investigate_objective")):
            if find_boxes_by_name(lines, self.lang.commission.matchers_for_all_locales(key)):
                return phase
        for key in ("enemies", "waves"):
            names = self.lang.crisis_raid.matchers_for_all_locales(key)
            if any(line.name.startswith(name) for name in names for line in lines):
                return "fight"
        return None

    def _chest_prompt(self, frame):
        return self._label(frame, (1115, 505, 1560, 650), "interact", module=self.lang.crisis_raid)

    def _route(self, raid, *, score_travel=None):
        """刷奖励时允许全程托管。刷评分时仅用托管赶路，出现宝箱目标就退出。"""
        auto = self.get_task_by_class(AutoCombatTask)
        combat = Combat(
            self,
            auto_lock_by_default=True,
            flash_settings=auto._flash_settings if auto is not None else FlashDefenseSettings,
        )
        deadline = self.active_time() + 900
        next_check = 0.0

        def combat_over():
            # 赶路时也有挑战计时条，必须使用实际的委托目标结束本波战斗。
            nonlocal next_check
            now = self.active_time()
            if now >= deadline:
                return True
            if now < next_check:
                return False
            next_check = now + 0.4
            frame = self.frame
            return frame is not None and (self._phase(frame) in ("travel", "reward") or self._failed(frame))

        combat.combat_end_condition = combat_over
        checkpoint = 0
        navigator = None
        wave_entry = None
        poll = OcrPoll()
        for frame in self.loop(900):
            if frame is None or self.is_loading_screen(frame):
                continue
            if not poll.due(self.active_time()):
                continue
            if self._failed(frame):
                return False
            phase = self._phase(frame)
            if not phase:
                if self._label(frame, (339, 265, 772, 340), "chest", module=self.lang.crisis_raid):
                    return True
                continue
            enabled = self._game_auto_combat_enabled(frame)
            if score_travel is not None:
                # 极短的战斗可能在观察到敌人目标前就结束，先关掉仍在运行的托管。
                if phase == "reward" and enabled is not True:
                    return True
                if score_travel.step(frame, phase, enabled):
                    continue
            elif enabled is not None:
                return True
            if phase == "fight":
                navigator = None
                # 631 和 6903 的场景表只有波次和开箱目标，起点仍有一个调查触发器。
                # 看到调查标记才移动。进入战斗后即使暂时没有敌人也不重新寻找入口。
                if raid.checkpoints == 1 and not checkpoint:
                    if wave_entry is None:
                        wave_entry = RaidNavigator(self, raid.map_id, 1)
                    if wave_entry.step(frame):
                        continue
                if combat.combat_once(raise_if_not_found=False):
                    checkpoint = max(1, checkpoint)
                continue
            chest = phase == "reward"
            if not navigator or navigator.chest != chest:
                if not chest:
                    checkpoint += 1
                    if checkpoint > raid.checkpoints:
                        message = self.tr("副本调查点与地图数据不符。")
                        if score_travel is not None:
                            self.log_warning(message)
                            return False
                        self._stop_failed_raid(RuntimeError(message))
                self.log_info(f"Raid {raid.map_id} {phase} {checkpoint}/{raid.checkpoints}")
                navigator = RaidNavigator(self, raid.map_id, checkpoint, chest=chest)
                if session := vars(self).get("queue_context"):
                    session.progress()
            if chest and self._chest_prompt(frame):
                return True
            navigator.step(frame)

    def _abort_stage(self, frame):
        """中止副本时只操作明确的挑战画面和退出副本确认框。"""
        labels = self.lang.crisis_raid
        prompt = self._text(frame, (572, 476, 1350, 596))
        prompts = labels.matchers_for_all_locales("exit_prompt")
        if prompt and any(isinstance(s, str) and _name(prompt) == _name(s) for s in prompts):
            if confirm := self._label(frame, (1095, 610, 1415, 710), "confirm", module=labels):
                self.click(confirm)
                return True
        elif self._phase(frame):
            self.send_key("esc")
            return True
        return False

    def _stop_failed_raid(self, failure: Exception) -> Never:
        try:
            self._leave(abort_stage=self._abort_stage)
        except TimeoutError as exc:
            raise failure from exc
        if isinstance(failure, (RuntimeError, CharDeadException)):
            raise CrisisRaidFailed(str(failure)) from failure
        raise failure


class CrisisRaidTask(CrisisRaidBase):
    sub_task_config_name = "CrisisRaidTask"
    sub_task_default_config = {PLAN_KEY: RaidPlan.default(max(LEVELS)).dump()}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("危机讨伐")
        self.icon = Icons.Task
        self.description = self.tr(
            "请先配置好单人队伍。先刷所选惊喜副本，未出现时跳过，再刷常驻副本。出现开箱弹窗时，按剩余钥石选择可领取的最高倍数，最多 3 倍。对应钥石不足时结束该副本，挑战失败时停止任务。"
        )
        self.default_config.update(self.sub_task_default_config)
        self.config_type[PLAN_KEY] = {"editor_factory": CrisisRaidEditor.from_form}

    def _ensure_target_unchanged(self, plan: RaidPlan):
        """日常使用选关快照，避免为运行中被换掉的副本消耗钥石。"""
        settings = self.config
        if self.has_account_binding:
            session = vars(self).get("queue_context")
            lookup = self.account_scope.lookup
            if session and PLAN_KEY in session.member.options:
                settings = session.member.options
            elif lookup and PLAN_KEY in (lookup(self.sub_task_config_name) or {}):
                settings = self._account_override_for(self.sub_task_config_name)
            else:
                settings = vars(self)["config"]
        if RaidPlan.load(settings.get(PLAN_KEY)) != plan:
            raise RuntimeError(self.tr("任务参数已变化，请重新配置。"))

    def _claim(self, frame, raid, before):
        if not self._label(frame, (339, 265, 772, 340), "chest", module=self.lang.crisis_raid):
            return None
        if self._keys(frame, CHEST_KEYS) != before or not key_matches(frame, raid.surprise, chest=True):
            return None
        button = self.find_button(self.box_of_screen(*CHEST_CLAIM_BOX), frame=frame, thresholds=CHEST_CLAIM_BUTTON)
        if not button or not self._label(frame, (1237, 686, 1535, 817), "claim"):
            return None
        action = self._chest_action(frame, button, raid.cost, power=before.count(raid))
        return (action, action is button) if action else None

    def _result(self, frame, raid):
        if not self._label(frame, (1630, 111, 1892, 181), "statistics", module=self.lang.crisis_raid):
            return None
        # 先点过 MVP 展示，再从本关结算页返回，绝不点再次挑战。
        if self._label(frame, (1219, 314, 1786, 444), "mvp", module=self.lang.crisis_raid):
            return self.box_of_screen(0.48, 0.88, 0.52, 0.92)
        title = _name(self._text(frame, (1320, 172, 1886, 257)))
        if not any(title.startswith(name) for name in self._names(raid)):
            return None
        return self._label(frame, (1060, 873, 1878, 1010), "panel_exit", module=self.lang.navigation)

    def _settle(self, raid, before):
        """处理游戏托管和手动开箱，回到讨伐列表即结束本次挑战。"""
        submitted = changed = False
        next_input = next_ocr = 0.0
        for frame in self.loop(900, raise_if_time_out=False):
            if frame is None:
                continue
            if self.is_loading_screen(frame):
                changed |= submitted
                next_ocr = 0.0
                continue
            now = self.active_time()
            if now < next_ocr:
                continue
            # 演出、领取后的过渡帧和结算页都要降频。发送操作后立即用新帧核对一次。
            next_ocr = now + SETTLE_POLL_INTERVAL
            if self._failed(frame):
                return False
            if self._board_open(frame):
                return True
            enabled = None
            if not submitted and not changed:
                enabled = self._game_auto_combat_enabled(frame)
                if enabled is not None and self._phase(frame):
                    if not enabled and now >= next_input:
                        self.send_key("f1")
                        next_input = self.active_time() + 1.5
                        next_ocr = 0.0
                    elif enabled:
                        next_ocr = now + AUTO_POLL_INTERVAL
                    continue

            if result := self._result(frame, raid):
                changed = True
                if now >= next_input:
                    self.click(result)
                    next_input = self.active_time() + 1.5
                    next_ocr = 0.0
                continue
            if changed:
                continue
            claim = self._claim(frame, raid, before)
            if submitted and (not claim or not claim[1]):
                # 弹窗、数量或余额有任何变化即停止重发，之后只处理结果。
                changed = True
                continue
            if claim and now >= next_input:
                action, submitted = claim
                self.click(action)
                next_input = self.active_time() + (2.0 if submitted else 0.6)
                next_ocr = 0.0
            elif (
                not claim
                and enabled is None
                and now >= next_input
                and self._phase(frame) == "reward"
                and self._chest_prompt(frame)
            ):
                self.send_key("f")
                next_input = self.active_time() + 1.4
                next_ocr = 0.0
        raise TimeoutError(self.tr("「{stage}」返回讨伐列表超时。").format(stage=self.tr(raid.name)))

    def run(self):
        try:
            plan = RaidPlan.load(self.config.get(PLAN_KEY))
        except ValueError as exc:
            raise ValueError(self.tr("副本配置已失效，请重新选择讨伐目标。")) from exc
        session = vars(self).get("queue_context")
        for key in (plan.surprise, plan.regular):
            raid = RAIDS[key]
            self.info_set(self.tr("讨伐目标"), self.tr(raid.name))
            for _ in self.loop(14400, yield_frame=False):
                before = self._prepare(raid)
                if before is None:
                    break
                self.log_info(f"Crisis raid {raid.id}, map {raid.map_id}, keys {before}")
                self._start(raid, before)
                try:
                    success = self._route(raid)
                except (TimeoutError, CharDeadException) as failure:
                    self._stop_failed_raid(failure)
                if success:
                    self._ensure_target_unchanged(plan)
                    success = self._settle(raid, before)
                if not success:
                    self._stop_failed_raid(
                        RuntimeError(self.tr("「{stage}」挑战失败，已停止危机讨伐。").format(stage=self.tr(raid.name)))
                    )
                self.info_add(self.tr(raid.name))
                if session:
                    session.progress()
        self._leave()
