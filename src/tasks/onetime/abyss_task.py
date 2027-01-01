"""只挑战当期汐变圜影，沿用游戏中各间已保存的队伍和被动。"""

import re
import unicodedata

from src.combat import Combat
from src.combat.flash_defense import FlashDefenseSettings
from src.combat.team_manager import TeamManager
from src.core.base_game_task import BaseGameTask
from src.core.detector.ocr_detector import OcrPoll
from src.data.page import page_login, page_main
from src.icons import Icons
from src.image import abyss
from src.image.combat_hud import battle_visible, hud_crop
from src.image.stability import changed_pixel_ratio
from src.interaction.key import hold_key
from src.tasks.trigger.auto_combat_task import AutoCombatTask

LEVEL_TIMEOUT = 900


class AbyssTask(BaseGameTask):
    ensure_main_on_start = False
    suspend_trigger_tasks = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("自动深渊")
        self.icon = Icons.Task
        self.description = self.tr("请先通关常驻深渊并配好队伍和被动。按顺序挑战当期未满三星的关卡，未获三星时停止。")

    def _box(self, left, top, right, bottom):
        return self.box_of_screen(left / 1920, top / 1080, right / 1920, bottom / 1080)

    def _text(self, frame, *bounds):
        boxes = self.ocr(box=self._box(*bounds), frame=frame, threshold=0.73)
        return "".join(unicodedata.normalize("NFKC", box.name) for box in boxes).replace(" ", "")

    def _tap(self, x, y):
        self.click_relative(x / 1920, y / 1080, down_time=0.07)

    def _on_board(self, frame):
        words = self.lang.abyss_survey
        return words.tide in self._text(frame, 60, 88, 471, 180) and words.title in self._text(frame, 14, 5, 366, 89)

    def _discard_button(self, frame):
        """用标题和右侧按钮确认深渊弹窗，只返回左侧的「放弃挑战」或「取消」。"""
        words = self.lang.abyss
        title = self._text(frame, 502, 403, 810, 474)
        if title == self.lang.abyss_survey.title:
            left, right = words.abandon, words.resume_challenge
        elif title == words.exit_challenge.replace(" ", ""):
            left, right = words.leave_without_saving, words.save_exit
        else:
            return None
        if not self.ocr(box=self._box(1086, 621, 1392, 707), frame=frame, match=right):
            return None
        buttons = self.ocr(box=self._box(806, 621, 1085, 707), frame=frame, match=left)
        return buttons[0] if len(buttons) == 1 else None

    def _open_tide(self):
        words = self.lang.abyss_survey
        next_input = 0
        poll = OcrPoll()
        for frame in self.loop(95):
            if frame is None or self.is_loading_screen(frame) or not poll.due(self.active_time()):
                continue
            if self._on_board(frame):
                return
            if self.active_time() < next_input:
                continue
            if button := self._discard_button(frame):
                self.click(button)
                poll.reset()
                next_input = self.active_time() + 1.2
                continue
            title = self._text(frame, 14, 5, 366, 89)
            if words.title in title:
                # 委托入口可能直接打开上次浏览的常驻页，也可能回到三种模式的选择页。
                mode = self._text(frame, 60, 88, 471, 180)
                if words.mode in mode or words.echo in mode or self._preparation(frame):
                    self.send_key("esc")
                elif words.tide in self._text(frame, 1390, 592, 1730, 710):
                    self._tap(1572, 517)
                else:
                    continue
            elif words.commission in title:
                if words.title in self._text(frame, 1430, 450, 1831, 597):
                    self._tap(1575, 654)
                elif words.gather in self._text(frame, 1020, 989, 1218, 1072):
                    self._tap(1100, 1035)
                else:
                    continue
            elif self._ui_page_appear_in_frame(page_main, frame):
                self.send_key("f4")
            elif self._ui_page_appear_in_frame(page_login, frame):
                self.ensure_main()
            else:
                continue
            poll.reset()
            next_input = self.active_time() + 1.5

    def _preparation(self, frame):
        words = self.lang.abyss_survey
        title = self._text(frame, 230, 270, 614, 322)
        if words.tide not in title:
            return None
        numeral = re.search("[IV]+$", title.upper())
        if not numeral or numeral[0] not in abyss.LEVELS:
            return None
        if words.challenge not in self._text(frame, 1395, 852, 1684, 958):
            return None
        if words.squad not in self._text(frame, 1076, 858, 1286, 947):
            return None
        return abyss.LEVELS.index(numeral[0]) + 1, abyss.objective_stars(frame, result=False)

    def _select_level(self, level, *, enter):
        """按关号查找，结算复核时即便星数不足也绝不重进。"""
        previous = selected = None
        since = next_input = 0
        poll = OcrPoll()
        for frame in self.loop(40):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            if not poll.due(self.active_time()):
                continue
            if selected is not None and self._preparation(frame) == (level, selected):
                return selected
            card = abyss.read_card(frame, level)
            if card is None or not self._on_board(frame):
                previous = None
                continue
            now = self.active_time()
            if card != previous:
                previous, since = card, now
                continue
            if now - since < 0.25 or now < next_input:
                continue
            if not card.visible:
                start, end = (0.23, 0.78) if card.x < 120 else (0.78, 0.23)
                self.long_press_drag((start, 0.5), (end, 0.5), hold=0.08, duration=0.48)
            elif card.stars is None:
                raise RuntimeError(self.tr("当期深渊第{level}关尚未解锁。").format(level=level))
            elif card.stars == 3 or not enter:
                return card.stars
            else:
                selected = card.stars
                self._tap(card.x, card.y - 210)
            previous = None
            next_input = self.active_time() + 1.1

    def _room(self, frame):
        if not TeamManager.team_state(frame)[0]:
            return False
        return self.lang.abyss_survey.tide in self._text(frame, 79, 14, 504, 80)

    def _approach(self, source):
        # 出生时正对触发点。用侧方地面核对位移，没走动就松开重按，波次开始或失去画面立即松键。
        ground = hud_crop(source, 220, 450, 610, 670)[::5, ::5].copy()
        since = self.active_time()
        with hold_key(self, "w") as device:
            if device is None:
                return
            for frame in self.loop(3, raise_if_time_out=False):
                if frame is None or self.is_loading_screen(frame) or self.executor.interaction is not device:
                    return
                if not self._room(frame) or self.lang.abyss_survey.go not in self._text(frame, 19, 307, 431, 378):
                    return
                if self.active_time() - since >= 0.45:
                    current = hud_crop(frame, 220, 450, 610, 670)[::5, ::5]
                    if changed_pixel_ratio(ground, current) < 0.06:
                        return
                    ground, since = current.copy(), self.active_time()

    def _buff(self, frame):
        return self.lang.abyss_survey.close in self._text(
            frame, 657, 982, 1320, 1075
        ) and self.lang.abyss.buff_title in self._text(frame, 689, 384, 1242, 464)

    def _result(self, frame):
        words = self.lang.abyss
        stars = abyss.objective_stars(frame, result=True)
        if stars is not None and words.results in self._text(frame, 1030, 319, 1656, 416).upper():
            box = self._box(850, 878, 1810, 1012)
            match = self.lang.navigation.matchers_for_all_locales("panel_exit")
        elif words.failed in self._text(frame, 602, 210, 1330, 322).upper():
            # 战败没有星标，只在左侧找「退出挑战」，避开右侧的重新挑战。
            stars = 0
            box = self._box(550, 740, 954, 856)
            match = words.matchers_for_all_locales("exit_challenge")
        else:
            return None
        buttons = self.ocr(box=box, frame=frame, match=match)
        if len(buttons) == 1:
            return stars, buttons[0]
        return None

    def _fight(self, level, before):
        words = self.lang.abyss
        auto = self.get_task_by_class(AutoCombatTask)
        combat = Combat(
            self,
            auto_lock_by_default=True,
            flash_settings=auto._flash_settings if auto is not None else FlashDefenseSettings,
        )
        deadline = self.active_time() + LEVEL_TIMEOUT
        combat.combat_end_condition = lambda: self.active_time() >= deadline
        next_input = 0
        progress = self.active_time()
        submitted = entered = False
        poll = OcrPoll()
        for frame in self.loop(LEVEL_TIMEOUT):
            if self.active_time() - progress > 100:
                raise TimeoutError(self.tr("深渊挑战长时间没有进展，请检查游戏画面。"))
            if frame is None:
                continue
            if self.is_loading_screen(frame):
                if submitted:
                    entered = True
                poll.reset()
                continue
            if not poll.due(self.active_time()):
                continue
            if self._room(frame):
                entered = True
                if battle_visible(frame):
                    # 方案切人超时、换波或演出均可能使调度器返回。只有结算页能判定整关结果。
                    if combat.combat_once(raise_if_not_found=False):
                        progress = self.active_time()
                elif self.lang.abyss_survey.go in self._text(frame, 19, 307, 431, 378):
                    self._approach(frame)
                continue
            if self.active_time() < next_input:
                continue
            if not entered and self._preparation(frame) == (level, before):
                submitted = True
                self._tap(1516, 904)
                next_input = self.active_time() + 3
                continue
            if self._buff(frame):
                entered = True
                self._tap(960, 1012)
            elif self._result(frame) is not None:
                return self._return_to_board()
            else:
                heading = self._text(frame, 602, 210, 1330, 322).upper()
                if words.room_cleared not in heading or words.continue_room != self._text(frame, 1123, 929, 1418, 1021):
                    continue
                # 单间通关不是整关三星，只在本间结算页点「继续」。
                self._tap(1264, 978)
            next_input = self.active_time() + 1.2

    def _return_to_board(self):
        # 动画中灰星会逐个点亮。只在星数稳定、返回按钮仍在的同一帧操作，离开结算后不再处理战斗。
        previous = confirmed = None
        since = next_input = 0
        poll = OcrPoll()
        for frame in self.loop(90):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            if not poll.due(self.active_time()):
                continue
            if confirmed is not None and self._on_board(frame):
                return confirmed
            if confirmed == 0:
                if button := self._discard_button(frame):
                    previous = None
                    if self.active_time() >= next_input:
                        self.click(button)
                        next_input = self.active_time() + 1.2
                    continue
                # 放弃进度后可能回到模式选择页，不能像任务启动时那样再次进入挑战。
                words = self.lang.abyss_survey
                if self._ui_page_appear_in_frame(page_main, frame) or (
                    words.title in self._text(frame, 14, 5, 366, 89)
                    and words.tide in self._text(frame, 1390, 592, 1730, 710)
                ):
                    return 0
            outcome = self._result(frame)
            if outcome is None:
                previous = None
                continue
            stars, button = outcome
            now = self.active_time()
            if stars != previous:
                previous, since = stars, now
                continue
            if now - since >= 0.35 and now >= next_input:
                confirmed = stars
                self.click(button)
                next_input = self.active_time() + 1.2

    def run(self):
        self._open_tide()
        for level in range(1, len(abyss.LEVELS) + 1):
            before = self._select_level(level, enter=True)
            self.logger.info(f"Abyss | {level}: {before}/3")
            if before == 3:
                continue
            result = self._fight(level, before)
            self.logger.info(f"Abyss | {level} result: {result}/3")
            if result != 3 or self._select_level(level, enter=False) != 3:
                self.log_info(self.tr("当期深渊第{level}关未获三星，已停止挑战。").format(level=level))
                return
        self.log_info(self.tr("当期深渊已全部三星通关。"))
