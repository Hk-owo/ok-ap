from src.char.base_char import BaseChar, SwitchPriority


class _RoleChar(BaseChar):
    """通用职业派生基类。以下划线命名，避免被 CharFactory 注册为可选角色。"""

    def _cast_skills(self, *keys: str) -> None:
        for key in keys:
            if not self.state.active or not self.is_current_char:
                return
            self.cast_skill(key)

    def _combo_attacks(self, count: int, heavy_time: float = 0.0, *, settle: float = 0.25) -> bool:
        if count > 0 and not self.normal_attack(count):
            return False
        return not (heavy_time > 0 and not self.hold_attack(heavy_time, settle=settle))

    def _has_openers(self) -> bool:
        return any(ally is not self and not ally.defer_opening for ally in self.combat.chars)

    def _openers_acted(self) -> bool:
        return self.combat.allies_acted_since(
            self,
            self.last_perform_end,
            predicate=lambda ally: not ally.defer_opening,
        )


class RoleEndow(_RoleChar):
    """赋予（治疗/护盾/减防/增益，离场触发星携技）：先手开盾加攻，普攻重击后离场。"""

    display_name = "赋予"
    ATTACK_COUNT = 4
    HEAVY_DOWN_TIME = 0.6

    def do_perform(self) -> None:
        self._cast_skills("r", "e", "q")
        self._combo_attacks(self.ATTACK_COUNT, self.HEAVY_DOWN_TIME)


class RoleAmplify(_RoleChar):
    """增幅（叠印记/全队增伤，离场触发星携技）：衔接普攻蓄力产印记，开大后离场留增益。"""

    display_name = "增幅"
    ATTACK_COUNT = 4
    HEAVY_DOWN_TIME = 0.85

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        # 若队里有其他先手辅助（如赋予），优先让其先开团队增益再上场叠印记。
        other_openers_acted = self.combat.allies_acted_since(
            self,
            self.last_perform_end,
            predicate=lambda ally: not ally.defer_opening and not isinstance(ally, RoleAmplify),
        )
        return SwitchPriority.NORMAL if other_openers_acted else SwitchPriority.NORMAL - 10

    def do_perform(self) -> None:
        self._cast_skills("e", "q")
        if not self._combo_attacks(self.ATTACK_COUNT, self.HEAVY_DOWN_TIME):
            return
        self._cast_skills("r")


class RoleProtagonist(_RoleChar):
    """主角（星临者：技能与4A派生重击提供全队防御穿透并复制印记）。"""

    display_name = "主角"
    ATTACK_COUNT = 4
    HEAVY_DOWN_TIME = 0.55

    def do_perform(self) -> None:
        self._cast_skills("e", "q")
        if not self._combo_attacks(self.ATTACK_COUNT, self.HEAVY_DOWN_TIME):
            return
        self._cast_skills("r")


class RoleBreak(_RoleChar):
    """破坏（削韧破盾与「趁胜追击」易伤，入场触发星携技）：Boss 未破盾时优先上场。"""

    display_name = "破坏"
    defer_opening = True
    ATTACK_COUNT = 3
    HEAVY_DOWN_TIME = 0.8

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.state.boss.broken:
            return SwitchPriority.LOW
        if self._has_openers() and not self._openers_acted():
            return SwitchPriority.LOW
        if self.combat.allies_acted_since(self, self.last_perform_end) or self._has_openers():
            return SwitchPriority.HIGH + 10
        return SwitchPriority.NORMAL

    def do_perform(self) -> None:
        self._cast_skills("e", "q")
        if not self._combo_attacks(self.ATTACK_COUNT, self.HEAVY_DOWN_TIME):
            return
        self._cast_skills("r")


class RoleBurst(_RoleChar):
    """爆发（短窗口倾泻伤害/消耗印记，入场触发星携技）：破盾期或全队铺垫后入场爆发。"""

    display_name = "爆发"
    defer_opening = True
    PRE_HEAVY_ATTACKS = 4
    HEAVY_DOWN_TIME = 0.75
    POST_HEAVY_ATTACKS = 4

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if (self.state.boss.broken
                and (self.last_perform_end < 0
                     or self.combat.time_elapsed_accounting_for_freeze(self.last_perform_end) >= 4.0)):
            return SwitchPriority.HIGH + 20
        if self.combat.allies_acted_since(self, self.last_perform_end):
            return SwitchPriority.HIGH
        return SwitchPriority.LOW

    def do_perform(self) -> None:
        self._cast_skills("q", "r", "e")
        if not self._combo_attacks(self.PRE_HEAVY_ATTACKS, self.HEAVY_DOWN_TIME):
            return
        if not self.state.active or not self.is_current_char:
            return
        self.normal_attack(self.POST_HEAVY_ATTACKS)


class RoleAssault(_RoleChar):
    """猛攻（主力驻场持续输出，入场触发星携技）：参考小玉方案，通过 action_frames 驻场循环。"""

    display_name = "猛攻"
    defer_opening = True
    FIELD_DURATION = 8.0
    ATTACK_STEP_INTERVAL = 0.18
    HEAVY_CYCLE_INTERVAL = 1.8
    HEAVY_DOWN_TIME = 0.65
    SKILL_CHECK_INTERVAL = 1.5

    def get_switch_priority(self, current_char: BaseChar | None = None) -> int:
        if self.combat.allies_acted_since(self, self.last_perform_end):
            return SwitchPriority.HIGH
        return SwitchPriority.LOW

    def do_perform(self) -> None:
        self.cast_rotation()
        now = self.task.active_time()
        next_attack = now
        next_heavy = now + 1.0
        next_skill = dict.fromkeys(("r", "e"), now + self.SKILL_CHECK_INTERVAL)
        for frame in self.action_frames(self.FIELD_DURATION):
            now = self.task.active_time()
            casted = False
            for key in ("r", "e"):
                if now >= next_skill[key] and self.skill_ready(key, frame=frame):
                    self.cast_skill(key)
                    next_skill[key] = self.task.active_time() + self.SKILL_CHECK_INTERVAL
                    casted = True
                    break
            if casted:
                continue
            if now < next_attack:
                continue
            if now >= next_heavy:
                if not self.hold_attack(self.HEAVY_DOWN_TIME):
                    return
                next_heavy = self.task.active_time() + self.HEAVY_CYCLE_INTERVAL
            elif not self.normal_attack(interval=0):
                return
            next_attack = self.task.active_time() + self.ATTACK_STEP_INTERVAL
