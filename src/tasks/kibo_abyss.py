"""Repeat the first room of the single-party Abyss for skill survey credit."""

import math

from src.combat.team_manager import TeamManager
from src.data.page import page_commission, page_main
from src.image import kibo_survey as kb
from src.image.combat_hud import skill_ready
from src.tasks import kibo_plan as plan
from src.tasks.kibo_survey import Survey
from src.tasks.queue_members import ReviewRequired


class AbyssSurvey(Survey):
    def __init__(self, task, report=None):
        super().__init__(task)
        self.report = report or (lambda message: None)
        self.abyss_words = task.lang.abyss_survey
        self.skipped = set()
        self.stock = {}
        self.scanned = 0
        self.total = 0
        self.rounds = 0
        self.steps = 0
        self.claims = 0

    def remember(self, record):
        record.data["abyss"] = {
            "day": record.data["day"],
            "total": self.total,
            "steps": self.steps,
            "claims": self.claims,
            "rounds": self.rounds,
        }
        record.save()

    def hall(self, f):
        return self.abyss_words.title in self.text(f, 14, 5, 366, 89)

    def mode(self, f):
        return self.abyss_words.mode in self.text(f, 272, 677, 586, 846)

    def card(self, f):
        return (
            self.abyss_words.mode in self.text(f, 60, 88, 471, 180)
            and self.abyss_words.tier in self.text(f, 504, 667, 719, 757).upper()
        )

    def prepare(self, f):
        return (
            self.abyss_words.tier in self.text(f, 228, 213, 584, 368).upper()
            and self.abyss_words.challenge in self.text(f, 1395, 852, 1684, 958)
            and self.abyss_words.squad in self.text(f, 1076, 858, 1286, 947)
        )

    def preset_menu(self, f):
        return self.abyss_words.squad in self.text(f, 20, 89, 332, 183)

    def apply(self, f, preset):
        rows = self.task.ocr(box=self.region(329, 181, 533, 874), frame=f, threshold=0.77)
        names = {}
        for b in rows:
            if num := self.catalog.squad_name(b.name):
                names[num] = round(b.center()[1] * 1080 / f.shape[0])
        if not names:
            return False
        if preset in names:
            y = names[preset]
            if not 195 <= y <= 842:
                return False
            prefix = self.text(f, 85, y - 24, 211, y + 23)
            if not prefix.startswith(f"{preset:02d}"):
                return False
            b, g, r = kb.region(f, 745, y, 7, 7).mean((0, 1))
            if r - b > 65 and g - b > 35 and r > 158:
                self.key("esc", 0.94)
                return True
            if abs(r - b) < 21 and r > 152:
                self.tap(744, y, 0.84)
        else:
            y1, y2 = (837, 224) if preset > max(names) else (227, 824)
            w, h = f.shape[1] / 1920, f.shape[0] / 1080
            self.task.executor.interaction.swipe(
                round(420 * w), round(y1 * h), round(420 * w), round(y2 * h), 355, settle_time=0.12
            )
            self.task.sleep(0.79)
        return False

    def open_room(self, preset):
        approved = False
        submissions = 0
        next_submit = 0
        self.task.ui_ensure(page_commission)
        for f in self.frames(110, "abyss selection"):
            if self.task.is_loading_screen(f):
                if submissions:
                    approved = False
                continue
            if submissions:
                if self.buff(f) or self.waiting(f):
                    return
                if not approved or not self.hall(f) or not self.prepare(f):
                    approved = False
                    continue
            elif self.preset_menu(f):
                approved = bool(self.apply(f, preset))
                continue
            if submissions or self.hall(f):
                if submissions or self.prepare(f):
                    if approved:
                        now = self.task.active_time()
                        if now < next_submit:
                            continue
                        if submissions >= 3:
                            raise TimeoutError("Kibo survey: challenge not accepted")
                        submissions += 1
                        next_submit = now + 4
                        self.tap(1516, 904, 1.23)
                    else:
                        self.tap(1180, 903, 0.95)
                elif self.card(f):
                    self.tap(652, 472, 1.22)
                elif self.mode(f) and self.abyss_words.echo in self.text(f, 554, 326, 930, 468):
                    self.tap(337, 591, 2.46)
                elif any(
                    word in self.text(f, 60, 88, 471, 181) for word in (self.abyss_words.tide, self.abyss_words.echo)
                ):
                    self.key("esc", 1.32)
            elif self.abyss_words.commission in self.text(f, 10, 4, 239, 91):
                if self.abyss_words.title in self.text(f, 1430, 450, 1831, 597):
                    self.tap(1575, 654, 2.12)
                elif self.abyss_words.gather in self.text(f, 1020, 989, 1218, 1072):
                    self.tap(1098, 1035, 1.05)

    def buff(self, f):
        return self.abyss_words.buff in self.text(f, 715, 377, 1138, 464) and self.abyss_words.close in self.text(
            f, 720, 973, 1200, 1065
        )

    def room(self, f):
        return TeamManager.team_state(f)[2] == 3 and self.abyss_words.mode in self.text(f, 90, 15, 437, 83)

    def waiting(self, f):
        return self.room(f) and self.abyss_words.go in self.text(f, 19, 307, 431, 378)

    def cast(self, slot):
        pending = None
        seen = 0
        for f in self.frames(14, "Q slot " + str(slot + 1)):
            if self.task.is_loading_screen(f) or not self.in_stage(f):
                seen = 0
                continue
            active = TeamManager.team_state(f)[1]
            if active != slot:
                seen = 0
                if pending is None and active in (0, 1, 2):
                    self.key(str(slot + 1), 0.64)
                continue
            ready = skill_ready(f, "q")
            if pending is not None and not ready:
                seen += 1
                if seen >= 2:
                    self.task.logger.info(f"Kibo survey | Q {slot + 1} OK")
                    return True
                continue
            seen = 0
            if ready and (pending is None or self.task.active_time() - pending >= 1.55):
                pending = self.task.active_time()
                self.key("q", 0.32)

    def in_stage(self, f):
        return self.room(f) and self.abyss_words.wave in self.text(f, 27, 304, 375, 377)

    def paused(self, f):
        return self.abyss_words.pause in self.text(f, 402, 464, 823, 616) and self.abyss_words.retry in self.text(
            f, 819, 676, 1160, 790
        )

    def start(self):
        pulses = 0
        for f in self.frames(85, "start challenge"):
            if self.task.is_loading_screen(f):
                continue
            if self.in_stage(f) and pulses:
                return
            if self.buff(f):
                self.tap(960, 1012, 0.72)
            elif self.waiting(f):
                if pulses >= 3:
                    raise TimeoutError("Abyss trigger")
                key, seconds = (("w", 1.57), ("a", 1.02), ("w", 0.7))[pulses]
                self.task.send_key(key, down_time=seconds)
                self.task.sleep(0.54)
                pulses += 1

    def pause_room(self, retry):
        attempts = 0
        next_click = 0
        restarting = retry
        for f in self.frames(95, "restart" if retry else "return"):
            if self.task.is_loading_screen(f):
                continue
            if attempts:
                if retry and (self.buff(f) or self.waiting(f)):
                    return True
                if self.hall(f) and self.card(f):
                    return False
            if self.paused(f):
                now = self.task.active_time()
                if now < next_click:
                    continue
                if attempts >= 3:
                    if not restarting:
                        raise TimeoutError("Kibo survey: pause menu did not close")
                    self.notice("重新挑战未响应，返回大厅复核本组")
                    restarting = False
                    attempts = 0
                self.tap(1008 if restarting else 535, 734, 0.96)
                next_click = now + 2.5
                attempts += 1
            elif not attempts and self.room(f):
                self.key("esc", 0.59)

    def close_hall(self):
        for f in self.frames(40, "world"):
            if self.task.is_loading_screen(f):
                continue
            if self.at(page_main, f):
                return
            if self.hall(f) and (self.mode(f) or self.card(f)):
                self.key("esc", 1.4)
            elif self.at(page_commission, f):
                self.key("esc", 1.1)

    def notice(self, message):
        self.task.logger.info("Abyss | " + message)
        self.report(message)
        if ctx := getattr(self.task, "queue_context", None):
            ctx.progress()

    def read(self, names):
        result = {}
        for name in names:
            try:
                result.update(super().read([name]))
            except TimeoutError as exc:
                # Skip an unreadable entry only when the codex grid returns.
                self.task.logger.warning(f"Abyss | {exc}")
                self.codex()
        return result

    def read_counts(self, names):
        counts = self.read(sorted(names, key=kb.INDEX.__getitem__))
        # Reopen only unconfirmed entries before skipping them for this run.
        missing = set(names) - counts.keys()
        if missing:
            counts.update(self.read(sorted(missing, key=kb.INDEX.__getitem__)))
        return counts

    def available(self, record):
        return (self.stock.keys() | set(record.team.get("members", []))) - self.skipped - {""}

    def collect(self, record, preset, cap):
        # Grow the inventory as the early tiers run out. Only read local labels.
        self.initialize(preset, record)
        limit = 45
        members = record.team.get("members", [])
        for page in range(self.scanned + 1, limit + 1):
            if len(plan.choose(self.available(record), record.progress, min(cap, 15), 12)) >= 12:
                break
            try:
                _, f = self.show_house(0, page)
            except TimeoutError:
                f = self.task.next_frame()
                if f is None or not self.house(f) or kb.selected_slot(f) != 0 or not kb.names_on(f):
                    raise
                self.scanned = limit
                break
            for i, word in enumerate(self.cards(f)):
                name = self.catalog.species(word)
                # Remember where to find our reserve pets after they rotate out.
                if name and (name in members or not kb.selected_pet(f, i)):
                    self.stock.setdefault(name, (page, i))
            self.scanned = page
            if page % 5 == 0:
                self.notice(f"已查 {page} 间小屋，找到 {len(self.stock)} 种")
            if kb.last_house(f):
                self.task.sleep(0.35)
                fresh = self.task.next_frame()
                if (
                    fresh is not None
                    and not self.task.is_loading_screen(fresh)
                    and self.house(fresh) == page
                    and kb.selected_slot(fresh) == 0
                    and kb.names_on(fresh)
                    and kb.last_house(fresh)
                ):
                    self.scanned = limit
                    break
        self.restore_labels()
        self.field()
        return self.available(record)

    def select(self, record, preset, cap):
        candidates = self.collect(record, preset, cap)
        verified = {}
        # Re-check a group before writing to the spare team, even with a cache.
        for _ in range(6):
            best = plan.choose(candidates, record.progress, cap)
            todo = [name for name in best if name not in verified]
            if not todo:
                break
            self.notice("核对 " + "、".join(todo))
            result = self.read_counts(todo)
            record.progress.update(result)
            record.save()
            verified.update(result)
            self.skipped.update(set(todo) - result.keys())
            candidates -= self.skipped
            if len(plan.choose(verified, verified, cap)) == 3:
                break
        group = plan.choose(verified, verified, cap)
        members = list(record.team.get("members", []))
        incoming = sorted((name for name in group if name not in members), key=self.stock.__getitem__)
        if not incoming:
            self.field()
            return group
        self.notice("编队 " + "、".join(group))
        self.check_editor(preset, record.team)
        # Retain matching members in their actual slots, including on partial teams.
        free = [i for i in range(plan.PARTY_SIZE) if i >= len(members) or members[i] not in group]
        # Fill a confirmed vacancy before displacing an existing pet.
        free.sort(key=lambda i: i >= len(members) or members[i] != "")
        for slot, name in zip(free, incoming, strict=False):
            try:
                self.assign(slot, name, self.stock[name])
            except (ValueError, TimeoutError) as exc:
                self.task.logger.warning(f"Abyss | skip {name}: {exc}")
                self.skipped.add(name)
                self.stock.pop(name, None)
                self.field()
                return []
            members[slot : slot + 1] = [name]
        self.save_team(preset, record.team, members)
        record.save()
        self.check_editor(preset, record.team)
        self.restore_labels()
        self.field()
        return group

    def battle(self, record, group, preset, cap, remaining):
        slots = [(i, name) for i, name in enumerate(record.team["members"]) if name in group]
        wanted = plan.goals(group, record.progress, cap)
        goal = max(wanted.values())
        # A companion that finishes early can reach another tier in the
        # same number of restarts, with no additional stage transitions.
        wanted = plan.fit_tiers(wanted, record.progress, cap)
        names = "、".join(group)
        self.notice(f"进入塑流 IV · {names}")
        self.open_room(preset)
        done = 0
        misses = 0
        for i in range(goal):
            start = self.task.active_time()
            try:
                self.start()
                for slot, name in slots:
                    if i < wanted[name]:
                        self.cast(slot)
                self.task.sleep(0.55)
                done += 1
            except TimeoutError as exc:
                self.task.logger.warning(f"Abyss | {exc}")
                misses += 1
            self.rounds += 1
            self.remember(record)
            ctx = getattr(self.task, "queue_context", None)
            retry = i + 1 < goal and remaining() > 72 and misses < 2 and not (ctx and ctx.should_yield())
            self.notice(f"{names} · 本组 {i + 1}/{goal} · 共确认 {self.total} 次")
            restarted = self.pause_room(retry)
            if not retry or not restarted:
                break
            self.task.logger.info(f"Abyss | room {i + 1} {self.task.active_time() - start:.1f}s")
        self.close_hall()
        return done

    def credit(self, record, group, baseline):
        self.notice("复核 " + "、".join(group))
        after = self.read_counts(group)
        delta = {}
        for name in group:
            if name not in after or after[name][0] <= baseline[name]:
                self.skipped.add(name)
                continue
            record.progress[name] = after[name]
            delta[name] = after[name][0] - baseline[name]
            self.steps += sum(baseline[name] < tier <= after[name][0] for tier in kb.TIERS)
        self.total += sum(delta.values())
        self.task.logger.info(f"Abyss | verified {delta}")
        self.remember(record)
        if self.claim():
            self.claims += 1
            self.remember(record)
        self.field()
        self.notice(f"已核实 {self.total} 次 · 达成 {self.steps} 档 · 领奖 {self.claims} 批")
        return bool(delta)

    def run(self, preset, minutes, cap, *, deadline=None):
        if not 5 <= preset <= 10 or (minutes != 0 and minutes < 5) or cap not in kb.TIERS:
            raise ValueError("Invalid survey settings")
        record = plan.Record(self.task, preset)
        previous = record.data.get("abyss", {})
        if previous.get("day") == record.data["day"]:
            self.total = previous["total"]
            self.steps = previous["steps"]
            self.claims = previous["claims"]
            self.rounds = previous["rounds"]
        initial = self.total
        self.notice("深渊 · 核对原队")

        def remaining():
            available = math.inf if minutes == 0 else minutes * 60 - record.elapsed()
            return min(available, deadline()) if deadline is not None else available

        if remaining() < 180:
            return 0
        for f in self.frames(10, "world"):
            if self.at(page_main, f) and not self.task.is_loading_screen(f):
                break
        original = self.squad()
        if original == preset:
            self.field()
            raise ValueError("The active team cannot be used as a reserve")
        failures = 0
        try:
            while remaining() > 180:
                group = self.select(record, preset, cap)
                if not group:
                    if self.scanned >= 45 and not plan.choose(self.available(record), record.progress, cap):
                        break
                    continue
                if remaining() < 120:
                    break
                before = {n: record.progress[n][0] for n in group}
                self.battle(record, group, preset, cap, remaining)
                good = self.credit(record, group, before)
                failures = 0 if good else failures + 1
                if failures >= 2:
                    raise ReviewRequired("No skill progress in two successive groups")
                if (ctx := getattr(self.task, "queue_context", None)) and ctx.should_yield():
                    break
        finally:
            record.save()
        self.field()
        if self.squad() != original:
            raise ReviewRequired("Unexpected active squad")
        self.field()
        return self.total - initial
