from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from ok import TaskDisabledException

from src.char.base_char import BaseChar, PerformResult
from src.char.luruka import Luruka
from src.char.roles import RoleAssault, RoleBreak, team_setup_tier
from src.combat.combat_events import AxisRule, CombatEvent
from src.image.ruby_ammo import read_ruby_ammo


class Ruby(RoleAssault):
    display_name = "红宝石"
    HEAVY_DOWN_TIME = 0.65
    MAGAZINE_FIRE_TIME = 4.0
    MAX_MAGAZINE_FIRE_TIME = 12.0
    AMMO_SAMPLE_INTERVAL = 0.25
    AMMO_READ_GRACE = 0.65
    FIRE_CLICK_INTERVAL = 0.2
    BURST_FIRE_TIME_PER_MARK = 5.0
    FIRE_SUPPLIERS = ("HanYouyou", "Terara")
    BREAKERS = ("Faridah", "Cathbelle", "Abby")
    BREAK_SUPPORTS = ("Luruka", "Starborn", "LanXiangzi", "Pengpeng", "Anais")
    SHORT_SUPPORTS = (*FIRE_SUPPLIERS, "Starborn", "Anais", "LanXiangzi", "Faridah")
    E_DEPENDENT_SUPPORTS = (*FIRE_SUPPLIERS, "Starborn", "Faridah")
    BURST_ALTERNATIVES = ("HanYouyou", "Starborn", "Faridah")
    MAX_SUPPORT_COOLDOWN = 60

    def _team_order(self) -> tuple[BaseChar, ...]:
        allies = [ally for ally in self.combat.chars if ally is not self]
        teammates = {ally.char_name: ally for ally in allies}
        if len(teammates) == 2:
            for name in self.BREAKERS:
                if name in teammates:
                    for support in self.BREAK_SUPPORTS:
                        if support in teammates:
                            return teammates[support], teammates[name]
            for name in self.FIRE_SUPPLIERS:
                if name in teammates:
                    for support in ("Starborn", "Anais"):
                        if support in teammates:
                            return teammates[name], teammates[support]

        # 有另一位提供专属队伍动作的主 C 时，沿用通用轮换，避免覆盖对方的轴。
        if any(ally.char_name in ("Morwyn", "TushanXiaoyu", "Peipei", "Ruby") for ally in allies):
            return ()
        return tuple(sorted(allies, key=lambda ally: (
            isinstance(ally, RoleBreak),
            team_setup_tier(ally, unbroken_boss=False),
            ally.index,
        )))

    def team_opener(self) -> BaseChar | None:
        order = self._team_order()
        return order[0] if order else None

    def team_action_for(self, current: BaseChar) -> Callable[[], PerformResult | None] | None:
        if current not in self._team_order():
            return None
        if current.char_name in self.SHORT_SUPPORTS:
            return partial(self._support_turn, current)
        action = current.prepare_support_turn if isinstance(current, Luruka) else current.do_perform
        return partial(self._complete_support_turn, current, action)

    def _complete_support_turn(
        self, char: BaseChar, action: Callable[[], PerformResult | None],
    ) -> PerformResult | None:
        result = action()
        if (result is not PerformResult.RETRY and self.state.active and char.is_current_char
                and self.state.pending_preempt is None):
            return self._finish_support_turn(char)
        return result

    def _support_turn(self, char: BaseChar) -> PerformResult:
        if not char.wait_action():
            return PerformResult.RETRY
        char.cast_skill_once("q")
        if char.char_name == "Faridah":
            char.cast_skill_once("r")
            # 战技后的追击窗口允许直接连点。
            if char.cast_skill_once("e").sent and not char.normal_attack(4, interval=0.2):
                return PerformResult.RETRY
        else:
            char.cast_skill_once("e")
            # 忒拉拉的星决最多会吃两枚火印，先留给红宝石续弹。
            if char.char_name != "Terara" or self.state.element_marks["fire"] >= 4:
                char.cast_skill_once("r")
        if not char.wait_action():
            return PerformResult.RETRY
        return self._finish_support_turn(char)

    def _finish_support_turn(self, char: BaseChar) -> PerformResult:
        if not self._wait_handoff(char):
            return PerformResult.RETRY
        char.emit("ruby.support_done")
        return PerformResult.COMPLETE

    def get_axis_rules(self) -> Sequence[AxisRule]:
        order = self._team_order()
        rotation_ended = AxisRule(
            name=f"ruby.rotation_ended:{self.index}",
            event="ruby.rotation_ended",
            source_index=self.index,
            action=partial(self._handoff, order=order) if order else None,
            switch=not order,
            stay=bool(order),
        )
        if not order:
            return (*super().get_axis_rules(), rotation_ended)
        return (
            AxisRule(
                name="ruby.on_boss_break",
                event="boss.broken",
                target=self,
                condition=lambda combat, _event: not combat.on_switch_cooldown(self),
                priority=25,
            ),
            AxisRule(
                name="ruby.team_handoff",
                event="*",
                condition=lambda _combat, event: event.name == "ruby.support_done",
                action=partial(self._handoff, order=order),
                switch=False,
                stay=True,
            ),
            # 这些职业交棒由红宝石的就绪检查统一处理。
            *(AxisRule(rule.event, name=rule.name, enabled=False)
              for ally in order for rule in ally.get_axis_rules()
              if rule.name and rule.switch and rule.event in (
                  "role.dps_done", "role.endow_ready", "role.amplify_ready", "role.break_done", "mitty.marks_ready",
              )),
            rotation_ended,
        )

    def _handoff(self, combat, event: CombatEvent, *, order: tuple[BaseChar, ...]) -> None:
        current = combat.get_current_char()
        if current is None or current.index != event.source_index or not self.state.hud_visible:
            return
        target = self._handoff_target(current, order)
        if target is not None and not combat.on_switch_cooldown(target):
            combat.request_preempt(target, reason=f"event:{event.name}", priority=9)

    def _handoff_target(self, current: BaseChar, order: tuple[BaseChar, ...]) -> BaseChar | None:
        cycle = (*order, self)
        if current not in cycle:
            return None
        if self.state.boss.broken and current is not self and not self.combat.on_switch_cooldown(self):
            return self
        index = cycle.index(current)
        candidates = (*cycle[index + 1:], *cycle[:index])
        return next((ally for ally in candidates if ally.char_name not in self.E_DEPENDENT_SUPPORTS
                     or not self.combat.skill_cooldown_blocks_turn(
                         ally, allow_burst=ally.char_name in self.BURST_ALTERNATIVES,
                     )), None)

    def _wait_handoff(self, current: BaseChar, *, allow_burst_interrupt: bool = True) -> bool:
        if allow_burst_interrupt and current is self and self.state.boss.broken and self.skill_ready("r"):
            return False
        order = self._team_order()
        target = self._handoff_target(current, order)
        if not order or (target is not None and not self.combat.on_switch_cooldown(target)):
            return True
        timeout = max(self.MAX_SUPPORT_COOLDOWN, self.combat.switch_cd) + 1
        for frame in current.action_frames(timeout):
            if allow_burst_interrupt and current is self and self.state.boss.broken and self.skill_ready("r", frame=frame):
                return False
            target = self._handoff_target(current, order)
            if target is not None and not self.combat.on_switch_cooldown(target):
                return True
        return False

    def _recognize_text(self, image):
        from src.combat.combat import NotInCombatException

        try:
            ocr = self.task.executor.ocr_lib()
            rows = ocr.ocr(image, det=False, cls=False) if ocr is not None else None
            if rows and rows[0]:
                return rows[0][0]
        except (TaskDisabledException, NotInCombatException):
            raise
        except Exception as exc:
            self.logger.debug(f"Ruby ammo OCR failed: {exc}")
        return "", 0.0

    def _ammo_count(self, frame) -> int | None:
        return read_ruby_ammo(frame, self._recognize_text)

    def _shoot_magazine(self, *, use_existing: bool = False, allow_heavy: bool = False,
                        prioritize_burst: bool = False) -> bool:
        if use_existing:
            next_sample = self.task.active_time()
            for frame in self.action_frames(self.AMMO_READ_GRACE):
                now = self.task.active_time()
                if now < next_sample:
                    continue
                next_sample = now + self.AMMO_SAMPLE_INTERVAL
                ammo = self._ammo_count(frame)
                if ammo is None:
                    continue
                if ammo > 0:
                    if not self._fire_rounds(self.MAGAZINE_FIRE_TIME, stop_on_empty=True,
                                             prioritize_burst=prioritize_burst):
                        return False
                    # 现有弹打完后，仅在 E 能补弹时再开下一段。
                    allow_heavy = False
                break
            else:
                if not self.wait_action():
                    return False

        if allow_heavy and not self.state.element_marks["fire"] and not self.state.boss.broken:
            if not self.hold_attack(self.HEAVY_DOWN_TIME, settle=0.25):
                return False
            if prioritize_burst and self.state.boss.broken and self.skill_ready("r"):
                return True
            ammo = self._ammo_count(self.task.frame)
            if ammo is not None and ammo > 0:
                return self._fire_rounds(self.MAGAZINE_FIRE_TIME, stop_on_empty=True, prioritize_burst=prioritize_burst)
            if not self.state.element_marks["fire"]:
                return self.normal_attack(3)
        if prioritize_burst and self.state.boss.broken and self.skill_ready("r"):
            return True
        if not self.state.element_marks["fire"] or not self.cast_skill_once("e").sent:
            return self.normal_attack(3) if allow_heavy else True
        return self._fire_rounds(self.MAGAZINE_FIRE_TIME, stop_on_empty=True, prioritize_burst=prioritize_burst)

    def _fire_rounds(self, duration: float, *, stop_on_empty: bool = False,
                     prioritize_burst: bool = False) -> bool:
        started = next_click = next_sample = last_decrease = self.task.active_time()
        previous_ammo = None
        timeout = self.MAX_MAGAZINE_FIRE_TIME if stop_on_empty else duration
        for frame in self.action_frames(timeout):
            if prioritize_burst and self.state.boss.broken and self.skill_ready("r", frame=frame):
                return True
            now = self.task.active_time()
            if stop_on_empty:
                if now >= next_sample:
                    ammo = self._ammo_count(frame)
                    next_sample = now + self.AMMO_SAMPLE_INTERVAL
                    if ammo == 0 and (previous_ammo or now - started >= self.AMMO_READ_GRACE):
                        return True
                    if ammo is not None:
                        if ammo > 0 and (not previous_ammo or ammo < previous_ammo):
                            last_decrease = now
                        previous_ammo = ammo
                if now - last_decrease >= duration:
                    return True
                if previous_ammo == 0 and now - started < self.AMMO_READ_GRACE:
                    continue
            if now < next_click:
                continue
            with self.combat.input_lock:
                if self.task.click(down_time=self.ATTACK_DOWN_TIME) is False:
                    return False
            next_click = self.task.active_time() + self.FIRE_CLICK_INTERVAL
        return self.wait_action()

    def _burst_fire_time(self) -> float | None:
        marks = self.state.element_marks
        mark_count = int(bool(marks["fire"])) + int(bool(marks["lightning"]))
        if (mark_count or self.state.boss.broken) and self.cast_skill("r"):
            return self.BURST_FIRE_TIME_PER_MARK * mark_count
        return None

    def do_perform(self) -> PerformResult:
        if not self.wait_action():
            return PerformResult.RETRY
        order = self._team_order()
        break_team = any(isinstance(ally, RoleBreak) for ally in order)
        broken_on_entry = self.state.boss.broken
        if not broken_on_entry:
            self.cast_skill_once("q")
            if not self._shoot_magazine(use_existing=True, allow_heavy=True, prioritize_burst=True):
                return PerformResult.RETRY
        checked_burst = broken_on_entry or self.state.boss.broken or not (break_team and self.state.boss.present)
        if checked_burst:
            burst_fire_time = self._burst_fire_time()
            if broken_on_entry:
                self.cast_skill_once("q")
            if burst_fire_time and (not self.wait_action(0.45) or not self._fire_rounds(burst_fire_time)):
                return PerformResult.RETRY
            if (broken_on_entry or burst_fire_time is not None) and not self._shoot_magazine(use_existing=True):
                return PerformResult.RETRY

        if not self.wait_action() or not self._wait_handoff(self, allow_burst_interrupt=not checked_burst):
            return PerformResult.RETRY
        self.emit("ruby.rotation_ended")
        self.emit("role.dps_done")
        return PerformResult.COMPLETE
