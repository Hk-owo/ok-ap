"""按当前目录顺序提升危机讨伐的历史最高评分，不开箱。"""

from src.combat import CharDeadException
from src.core.detector.ocr_detector import OcrPoll
from src.data.crisis_raid import LEVELS, ROMAN, Raid, RaidGrade, choices
from src.icons import Icons
from src.image.crisis_raid import stage_grade, stage_rows, stage_stars
from src.tasks.crisis_navigation import read_marker
from src.tasks.onetime.crisis_raid_task import BOARD_KEYS, BOARD_TITLE, CrisisRaidBase, KeyStock, _name

TARGET = "目标评分"
DIFFICULTIES = "危机讨伐等级"
GRADES = [grade.name for grade in RaidGrade if grade]
LEVEL_OPTIONS = {d: f"{ROMAN[d]}  Lv.{level}" for d, level in LEVELS.items()}


class AutoTravelLocked(Exception):
    """补打前仍未出现托管入口，不能再按普通手动路线打一遍。"""


class ScoreTravel:
    """一次挑战独有的 F1 状态。开启只用于调查，进战确认关闭后交给脚本输出。"""

    def __init__(self, task, raid: Raid, *, require_auto=False):
        self.task = task
        self.raid = raid
        self.require_auto = require_auto
        self.unlocked = False
        self.entered = None
        self.requested = None
        self.next_toggle = 0.0
        self.at_start = True

    def step(self, frame, phase, enabled):
        """返回 True 表示仍在等托管切换或由游戏赶路，本帧不能手动操作。"""
        now = self.task.active_time()
        if self.entered is None:
            self.entered = now
        if enabled is None:
            # 演出中按钮会消失。曾经看到按钮后，未知帧不能作为托管已关闭的证据。
            if self.unlocked:
                return True
            if self.require_auto:
                if now - self.entered >= 5:
                    raise AutoTravelLocked
                return True
            return now - self.entered < 0.35

        if phase != "reward":
            self.unlocked = True
        moving = phase == "travel"
        # 波次图可能在触发第一个调查点前就显示敌人目标。
        if self.at_start and phase == "fight" and self.raid.checkpoints == 1:
            moving = read_marker(self.task, frame) is not None
        if not moving or phase == "travel":
            self.at_start = False

        if enabled == moving:
            if self.requested is not None and self.requested != enabled and now < self.next_toggle:
                return True
            self.requested = None
            return moving
        if self.requested != moving or now >= self.next_toggle:
            self.task.send_key("f1")
            self.requested = moving
            self.next_toggle = self.task.active_time() + 1.2
        return True


class CrisisRaidScoreTask(CrisisRaidBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("刷危机讨伐评分")
        self.icon = Icons.Task
        self.description = self.tr(
            "按等级从低到高挑战未达标的副本，不领取宝箱。若首战前未解锁自动战斗，三星通关后评分仍未达标，则用自动战斗赶路再挑战一次。"
        )
        self.default_config.update({TARGET: RaidGrade.S.name, DIFFICULTIES: list(LEVEL_OPTIONS.values())})
        self.config_type.update(
            {
                TARGET: {"type": "drop_down", "options": list(GRADES)},
                DIFFICULTIES: {"type": "multi_selection", "options": list(LEVEL_OPTIONS.values())},
            }
        )

    def _score_page(self, frame, difficulty):
        rows = stage_rows(frame)
        if not rows:
            return None
        page = {}
        for row, box in zip(rows, self._row_names(frame, rows), strict=True):
            if not box:
                return None
            name = _name(box.name)
            match = [r for r in choices(difficulty, row.surprise) if name in self._names(r)]
            grade = stage_grade(frame, row.y)
            if len(match) != 1 or match[0] in page or grade is None:
                return None
            page[match[0]] = grade
        return abs(rows[0].y - 206) <= 3, page

    def _scores(self, difficulty, before: KeyStock | None = None) -> dict[Raid, RaidGrade]:
        """按界面顺序保留 ID。两场惊喜同时出现时，常驻列表末项需要滚动。"""
        regular = set(choices(difficulty, False))
        top = previous = None
        since = next_input = 0.0
        poll = OcrPoll()
        for frame in self.loop(60, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            now = self.active_time()
            if now < next_input or not poll.due(now):
                continue
            if not self._board_open(frame):
                top = previous = None
                if self._open_menu(frame):
                    next_input = self.active_time() + 1.2
                continue
            level = self._board_level(frame)
            stock = self._keys(frame, BOARD_KEYS)
            if not level or not stock:
                previous = None
                continue
            page = self._score_page(frame, level) if level == difficulty else None
            if level == difficulty and page is None:
                previous = None
                continue
            current = (level, stock, page)
            if previous != current:
                previous, since = current, now
                continue
            if now - since < 0.25:
                continue
            if before is not None and before != stock:
                raise RuntimeError(self.tr("刷评分期间钥石余额发生变化，请核对后再运行。"))
            if page is None:
                top = None
                self._change_level(frame, difficulty)
            else:
                at_top, visible = page
                if top is None:
                    if at_top:
                        top = visible
                else:
                    # 恰好滚过一整行时，第二条惊喜也会对齐首行。保留前一页的第一条。
                    overlap = [raid for raid in visible if raid in top]
                    if not overlap or any(top[r] != visible[r] for r in overlap):
                        top = None
                    else:
                        top.update(visible)
                if top is not None and regular.issubset(top):
                    return top
                self._scroll(0.32, toward_top=top is None)
            previous = None
            next_input = self.active_time() + 1.1
        raise TimeoutError(self.tr("无法核对「{stage}」的最新评分。").format(stage=LEVEL_OPTIONS[difficulty]))

    def _clear_stars(self, raid: Raid, grade: RaidGrade) -> int | None:
        """退本重排或翻页后，核对本关的列表评分和右侧详情。这里只选中行，不进编队。"""
        previous = None
        since = next_input = 0.0
        poll = OcrPoll()
        for frame in self.loop(15, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            now = self.active_time()
            if now < next_input or not poll.due(now):
                continue
            if not self._board_open(frame) or self._board_level(frame) != raid.difficulty:
                previous = None
                continue
            row, absent, scroll_up = self._list_target(frame, raid)
            if row is not None and stage_grade(frame, row) != grade:
                previous = None
                continue
            selected = row is not None and self._has_name(frame, BOARD_TITLE, raid)
            stars = stage_stars(frame) if selected else None
            current = (row, absent, scroll_up, selected, stars)
            if previous != current:
                previous, since = current, now
                continue
            if now - since < 0.25:
                continue
            if absent:
                return None
            if selected and stars is not None:
                return stars
            if scroll_up is not None:
                self._scroll(0.32, toward_top=scroll_up)
            elif row is not None and not selected:
                self.click_relative(0.23, row / 1080, down_time=0.07)
            else:
                continue
            previous = None
            next_input = self.active_time() + 1.1
        return None

    def _attempt(self, raid, *, retry):
        before = self._prepare(raid, require_keys=False)
        if before is None:  # 限时惊喜在选关前已消失
            return None
        travel = ScoreTravel(self, raid, require_auto=retry)
        self.log_info(f"Score raid {raid.id} retry={retry} keys={before}")
        self._start(raid, before)
        try:
            won = self._route(raid, score_travel=travel)
        except AutoTravelLocked:
            self.log_info(self.tr("未检测到自动战斗，取消补打。"))
            won = False
        except (CharDeadException, TimeoutError) as exc:
            self.log_warning(str(exc))
            won = False
        self._leave(abort_stage=self._abort_stage, stop_at_board=True)
        scores = self._scores(raid.difficulty, before)
        self.log_info(f"Score raid {raid.id} won={won} auto={travel.unlocked} best={scores.get(raid)!r}")
        return scores, won, travel.unlocked

    def _run_level(self, difficulty, target):
        scores = self._scores(difficulty)
        # 首次通关后未通关的行会上移，按进入这个等级时的顺序逐项重新定位。
        order = tuple(scores)
        for raid in order:
            if raid not in scores or scores[raid] >= target:
                continue
            name = f"{ROMAN[difficulty]} {self.tr(raid.name)}"
            self.info_set(self.tr("当前副本"), name)
            if session := vars(self).get("queue_context"):
                session.progress()
            for retry in (False, True):
                result = self._attempt(raid, retry=retry)
                if result is None:
                    break
                scores, won, had_auto = result
                grade = scores.get(raid)
                if grade is None:
                    self.log_warning(self.tr("无法核对「{stage}」的最新评分。").format(stage=name))
                    break
                label = grade.name if grade else self.tr("未通关")
                self.info_set(name, label)
                if grade >= target:
                    break
                if not retry and won and not had_auto and grade != RaidGrade.UNRATED:
                    stars = self._clear_stars(raid, grade)
                    self.log_info(f"Score raid {raid.id} stars={stars} best={grade.name} target={target.name}")
                    if stars == 3:
                        continue
                self.log_warning(
                    self.tr("「{stage}」最高评分为 {grade}，未达到 {target}，继续下一关。").format(
                        stage=name, grade=label, target=target.name
                    )
                )
                break

    def run(self):
        grade = self.config.get(TARGET)
        selected = self.config.get(DIFFICULTIES)
        if (
            grade not in GRADES
            or not isinstance(selected, list)
            or any(s not in LEVEL_OPTIONS.values() for s in selected)
        ):
            raise ValueError(self.tr("请重新选择目标评分和危机讨伐等级。"))
        if not selected:
            self.log_warning(self.tr("未选择危机讨伐等级，已跳过。"))
            return
        for d in sorted(LEVEL_OPTIONS):
            if LEVEL_OPTIONS[d] in selected:
                self.info_set(self.tr("危机讨伐等级"), LEVEL_OPTIONS[d])
                self._run_level(d, RaidGrade[grade])
        self._leave()
