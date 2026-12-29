"""Inspect the reserve squad and verify skill counts in the codex."""

from itertools import chain

from src.data.feature_list import FeatureList
from src.data.page import page_commission, page_main, page_menu
from src.image import kibo_survey as kb
from src.image.panel_close import panel_close_visible


class Survey:
    def __init__(self, task):
        self.task = task
        self.words = task.lang.kibo_survey
        self.catalog = kb.Codex(task.lang)
        self.names_before = None

    def region(self, left, top, right, bottom):
        return self.task.box_of_screen(left / 1920, top / 1080, right / 1920, bottom / 1080)

    def text(self, f, left, top, right, bottom, *, threshold=0.76):
        boxes = self.task.ocr(box=self.region(left, top, right, bottom), frame=f, threshold=threshold)
        return "".join(kb.normalize(b.name) for b in boxes)

    def lines(self, f, bounds):
        boxes = self.task.ocr_batch([self.region(*b) for b in bounds], frame=f, threshold=0.65)
        return [kb.normalize(b.name) if b else "" for b in boxes]

    def cards(self, f, w=42, h=10, *, indices=range(30)):
        centers = [kb.slot_center(i) for i in indices]
        labels = self.lines(f, [(x - w, y - h, x + w, y + h) for x, y in centers])
        for width, height, contrast in ((42, 10, True), (52, 13, False)):
            missing = [i for i, label in enumerate(labels) if not self.catalog.species(label)]
            if not missing:
                break
            boxes = [(x - width, y - height, x + width, y + height) for x, y in (centers[i] for i in missing)]
            for i, word in zip(missing, self.lines(kb.label_image(f, contrast=contrast), boxes), strict=True):
                if self.catalog.species(word):
                    labels[i] = word
        return labels

    def tap(self, x, y, delay=0.62):
        self.task.click(x / 1920, y / 1080, down_time=0.075)
        self.task.sleep(delay)

    def key(self, name, delay=0.68):
        self.task.send_key(name, down_time=0.1)
        self.task.sleep(delay)

    def frames(self, seconds, label):
        for f in self.task.loop(seconds, raise_if_time_out=False):
            if f is not None and f.shape[0] >= 720 and abs(f.shape[1] / f.shape[0] - 16 / 9) < 0.012:
                yield f
            self.task.sleep(0.1)
        raise TimeoutError("Kibo survey: " + label)

    def edit(self, f):
        return self.words.quick in self.text(f, 15, 9, 267, 88)

    def house(self, f):
        m = self.words.house.search(self.text(f, 820, 370, 1100, 450))
        return int(m[1]) if m and self.edit(f) else None

    def dismiss_card(self, f, slot_x=None):
        # A pet tooltip can cover the last digit of the house number or
        # obscure the grid. Verify its title and skill row before dismissing.
        if self.words.save not in self.text(f, 1440, 940, 1880, 1030):
            return False
        marker = self.words.skill_level.upper()
        # The tooltip itself can hide the selected slot or have an unreadable name.
        if (
            slot_x is not None
            and (left := kb.tooltip_left(f, slot_x)) is not None
            and self.text(f, left, 700, left + 404, 907).upper().count(marker) >= 2
        ):
            self.tap(309, 265, 0.68)
            return True
        titles = self.task.ocr(box=self.region(320, 204, 1700, 417), frame=f, threshold=0.70)
        for title in titles:
            if not self.catalog.species(title.name):
                continue
            # Full-width OCR shrinks the small level labels. Anchor the crop to
            # the card title so labels outside this card cannot count either.
            left = max(0, round(title.x * 1920 / f.shape[1]) - 20)
            levels = self.text(f, left, 700, min(left + 404, 1920), 907)
            if levels.upper().count(marker) >= 2:
                self.tap(309, 265, 0.68)
                return True
        return False

    def show_house(self, slot, house=None):
        # The initial squad check never needs to page through the collection.
        for f in self.frames(12 if house is None else 42, "kibo list"):
            if self.task.is_loading_screen(f) or not self.edit(f):
                continue
            current = self.house(f)
            selected = kb.selected_slot(f)
            if self.dismiss_card(f):
                continue
            if not current and self.words.choose not in self.text(f, 840, 369, 1080, 465):
                continue
            if selected != slot or not current:
                self.tap(*kb.PET_CENTERS[slot], 0.85)
            elif not kb.names_on(f):
                self.tap(543, 1013)
            elif house is not None and current != house:
                self.tap(125 if current > house else 1782, 670, 0.86)
            else:
                return current, f

    def assign(self, slot, name, spot):
        page, index = spot
        x, y = kb.slot_center(index)
        sent = False
        # Page travel must not use up the time for verifying the actual assignment.
        _, first = self.show_house(slot, page)
        mismatch = 0
        for f in chain((first,), self.frames(12, "assign " + name)):
            if self.task.is_loading_screen(f) or not self.edit(f):
                continue
            if sent and self.dismiss_card(f, x):
                continue
            if self.house(f) != page or kb.selected_slot(f) != slot or not kb.names_on(f):
                continue
            current = self.catalog.species(self.cards(f, indices=[index])[0])
            if current != name:
                mismatch += 1
                if mismatch >= 3:
                    raise ValueError("Kibo moved or unreadable: " + name)
                self.task.sleep(0.25)
                continue
            mismatch = 0
            if kb.selected_pet(f, index):
                if not sent:
                    raise ValueError("Already assigned to a different member")
                if kb.texture(f, kb.PET_CENTERS[slot]) > 10:
                    return
                continue
            sent = True
            self.tap(x, y - 32, 0.99)

    def at(self, page, frame):
        return self.task._ui_page_appear_in_frame(page, frame)

    def codex_grid(self, f):
        rows = self.task.ocr(box=self.region(105, 115, 1780, 191), frame=f, threshold=0.68)
        cells = [""] * 7
        for item in rows:
            x = item.center()[0] * 1920 / f.shape[1]
            col = round((x - 184) / 241)
            if 0 <= col < 7 and abs(x - 184 - col * 241) < 63:
                cells[col] = item.name
        return self.catalog.page_index(cells)

    def ecology_visible(self, f):
        return self.words.ecology in self.text(f, 1240, 358, 1624, 439)

    def codex(self, name=None):
        index = self.catalog.labels[kb.NUMBER[name]] if name else 0
        target, position = divmod(index, 21)
        attempts = 0

        for f in self.frames(36, "codex " + (name or "")):
            if self.task.is_loading_screen(f):
                continue
            if self.at(page_main, f):
                self.key("esc", 0.88)
            elif self.at(page_menu, f) and self.words.codex in self.text(f, 1210, 867, 1470, 1038):
                self.tap(1342, 973, 1)
            elif self.words.codex in self.text(f, 11, 6, 302, 92):
                page = self.codex_grid(f)
                if page is None:
                    if not self.ecology_visible(f):
                        if self.words.locked in self.text(f, 530, 760, 1385, 870, threshold=0.68):
                            if name and attempts:
                                self.task.logger.info(f"Survey | {name} 图鉴未解锁，跳过")
                                name = None
                            self.key("esc", 0.8)
                        continue
                    if name and self.catalog.entry_matches(self.text(f, 21, 163, 765, 310), name):
                        return f
                    self.key("esc", 1)
                elif name is None:
                    return None if attempts else f
                elif page != target:
                    self.tap(1855 if page < target else 61, 535, 0.82)
                else:
                    if attempts >= 3:
                        self.task.logger.warning(f"Survey | {name} 详情未确认，跳过")
                        return None
                    row, col = divmod(position, 7)
                    attempts += 1
                    self.tap(223 + 241 * col, 246 + 284 * row, 1.45)
            elif self.at(page_commission, f):
                self.key("esc", 0.95)

    def detail(self, f, name):
        words = self.task.ocr(box=self.region(1263, 217, 1818, 525), frame=f, threshold=0.67)
        line = "".join(kb.normalize(box.name) for box in words)
        if self.words.ecology not in line and not self.ecology_visible(f):
            # The model can cover the heading after the first frame. Confirm the
            # printed ID, then apply the same checks to both single and wrapped rows.
            header = self.text(f, 21, 163, 765, 310, threshold=0.68)
            if self.catalog.entry_number(header) != kb.NUMBER[name]:
                return
        exp = self.words.level_exp.search(line)
        band = int(exp[2]) if exp else None
        result = self._skill_row(f, name, words)
        if result is None:
            # A second, tighter detection pass can separate a wrapped name from
            # the badge. Apply the same identity, counter and final tick checks.
            row = self.task.ocr(box=self.region(1442, 415, 1804, 519), frame=f, threshold=0.67)
            result = self._skill_row(f, name, row)
        if result:
            return *result, band

    def _skill_row(self, f, name, words):
        title_parts = []
        values = set()
        for box in words:
            text = kb.normalize(box.name)
            x, y = box.center()
            y = y * 1080 / f.shape[0]
            # Keep the AXP badge out of wrapped words such as 技 / 能3次.
            if x * 1920 / f.shape[1] <= 1420 or not 425 <= y <= 510:
                continue
            if y >= 460 and (value := kb.counter(text)):
                values.add(value)
            else:
                title_parts.append((y, x, text))
        title = "".join(text for _, _, text in sorted(title_parts))
        skill = self.words.skill.fullmatch(title)
        if not skill:
            return
        observed, target = skill["name"], skill["goal"]
        if observed != self.catalog.names[name]:
            if not self.catalog.possible_misread(observed, name):
                return
            header = self.text(f, 21, 163, 765, 310, threshold=0.68)
            if self.catalog.entry_number(header) != kb.NUMBER[name]:
                return
        if len(values) == 1:
            have, goal = values.pop()
            if target == str(goal):
                return have, goal
        elif not values and target == str(kb.TIERS[-1]) and kb.skill_checked(f):
            # No counter at the final tier. Never infer it from the goal alone.
            return kb.TIERS[-1], kb.TIERS[-1]

    def read(self, names):
        result = {}
        for name in names:
            f = self.codex(name)
            if f is None:
                continue
            data = self.detail(f, name)
            self.task.sleep(0.25)
            for fresh in self.task.loop(3, raise_if_time_out=False):
                if fresh is None or self.task.is_loading_screen(fresh):
                    data = None
                    self.task.sleep(0.1)
                    continue
                later = self.detail(fresh, name)
                # The optional level XP label can flicker independently of the skill row.
                if later and data and data[:2] == later[:2]:
                    result[name] = later if later[2] is not None else data
                    self.task.logger.info(f"Survey | {name} {later[0]}/{later[1]}")
                    break
                data = later
                self.task.sleep(0.25)
            else:
                self.task.screenshot(f"KiboSurvey_Skill_{kb.INDEX[name]}", frame=f)
                self.task.logger.warning(f"Survey | {name} 技能计数未连续确认，跳过")
        self.codex()
        return result

    def team(self, f):
        if self.text(f, 15, 6, 220, 85) != self.words.party:
            return
        preset = self.catalog.squad_name(self.text(f, 1510, 0, 1810, 98))
        if not preset:
            return
        action = self.text(f, 1588, 944, 1870, 1040)
        if action == self.words.activate and self.words.edit in self.text(f, 1284, 943, 1572, 1040):
            return preset, False
        if action == self.words.edit:
            return preset, True

    def leave_panel(self, f):
        """True on the field, False after an action, None on an unknown panel."""
        message = self.text(f, 639, 463, 1300, 594)
        if (
            self.words.inactive in message
            and self.words.leave in message
            and self.text(f, 1100, 620, 1380, 709) == self.words.confirm
        ):
            self.tap(1248, 661, 1)
        elif self.at(page_main, f):
            return True
        elif self.edit(f) or self.at(page_menu, f) or self.team(f) or self.words.codex in self.text(f, 11, 6, 302, 92):
            self.key("esc", 1.04)
        elif self.at(page_commission, f):
            self.key("esc", 1.1)
        else:
            return None
        return False

    def reward_visible(self, f):
        return self.words.level in self.text(f, 790, 277, 1326, 408) and self.words.proceed in self.text(
            f, 795, 925, 1165, 1045
        )

    def field(self):
        last = None
        try:
            for f in self.frames(46, "field"):
                if self.task.is_loading_screen(f):
                    continue
                last = f
                # A delayed overlay can cover a still recognizable page. Only
                # dismiss it here, never submit or credit another reward.
                if self.task._handle_bond_level_up(f) or self.task.handle_claim_popup(f):
                    self.task.sleep(0.8)
                    continue
                if self.reward_visible(f):
                    self.tap(960, 985, 1.1)
                    continue
                result = self.leave_panel(f)
                if result:
                    return
                if result is None and (
                    panel_close_visible(f)
                    or self.task.find_one(FeatureList.close_button, frame=f)
                    or self.codex_grid(f) is not None
                ):
                    self.key("esc", 1.04)
        except TimeoutError:
            if last is not None:
                self.task.screenshot("KiboSurvey_Field", frame=last)
            raise

    def squad(self, target=None):
        chosen = False
        for f in self.frames(54, "squad"):
            if self.task.is_loading_screen(f):
                continue
            if state := self.team(f):
                n, active = state
                if target is None:
                    if active:
                        return n
                    continue
                if n != target:
                    self.tap(1797 if (target - n) % 10 <= 5 else 120, 540, 0.98)
                elif active:
                    raise ValueError("Active team cannot be edited")
                else:
                    self.tap(1454, 1001, 1.35)
                    chosen = True
            elif self.edit(f) and chosen:
                if self.words.choose in self.text(f, 840, 369, 1080, 465):
                    return f
            elif self.at(page_menu, f) and self.words.party in self.text(f, 1315, 57, 1385, 98):
                self.tap(1346, 54, 1.52)
            elif self.at(page_main, f):
                self.key("esc", 0.94)
            else:
                self.leave_panel(f)

    def check_editor(self, preset, team, *, allow_empty=False):
        frame = self.squad(preset)
        if self.names_before is None:
            self.names_before = kb.names_on(frame)
        if allow_empty and kb.new_party(frame, 0):
            for fresh in self.frames(4, "empty reserve"):
                if self.edit(fresh) and self.words.choose in self.text(fresh, 840, 369, 1080, 465):
                    if kb.new_party(fresh, 0):
                        return False
                    break
        if not team.get("signature"):
            raise ValueError("The chosen squad already has members")
        try:
            self.show_house(0)
        except TimeoutError:
            # Nothing was written. Only back out of the verified editor,
            # then re-enter the same inactive preset and check all six slots.
            fresh = self.task.next_frame()
            if (
                fresh is None
                or self.task.is_loading_screen(fresh)
                or not self.edit(fresh)
                or self.words.save not in self.text(fresh, 1440, 940, 1880, 1030)
            ):
                raise
            self.task.logger.warning("Survey | reopening reserve editor after list timeout")
            self.key("esc", 1.05)
            self.squad(preset)
            self.show_house(0)
        members = team.get("members", [])
        previous = None
        for f in self.frames(5, "unexpected squad members"):
            if self.task.is_loading_screen(f) or not self.house(f) or kb.selected_slot(f) != 0:
                previous = None
                continue
            observed = kb.lineup(f)
            if kb.matches(observed, team["signature"]):
                return True
            # Only accept a new vacancy at startup. The empty stand animates,
            # so recheck its marker and the other five portraits on re-entry.
            slot = kb.vacant_slot(f)
            if (
                slot is None
                or slot >= len(members)
                or (members[slot] and not allow_empty)
                or not kb.matches(observed, team["signature"], vacant=slot)
            ):
                previous = None
                continue
            if previous == slot:
                members[slot] = ""
                team["signature"][3 + slot] = observed[3 + slot]
                return True
            previous = slot

    def save_team(self, preset, team, members):
        _, f = self.show_house(0)
        signature = kb.lineup(f)
        for f in self.frames(22, "confirm team"):
            if state := self.team(f):
                if state[0] != preset:
                    raise ValueError("Unexpected squad")
                team.update(signature=signature, members=members)
                return
            if (
                self.house(f)
                and kb.selected_slot(f) == 0
                and kb.matches(kb.lineup(f), signature)
                and self.words.save in self.text(f, 1440, 940, 1880, 1030)
            ):
                self.tap(1708, 997, 1.52)

    def initialize(self, preset, record):
        if self.check_editor(preset, record.team, allow_empty=True):
            return
        for slot in range(3):
            for f in self.frames(10, "fill empty role"):
                if not self.edit(f) or self.words.choose not in self.text(f, 840, 369, 1080, 465):
                    continue
                if kb.new_party(f, slot + 1):
                    break
                if kb.new_party(f, slot):
                    self.tap(295 + 147 * slot, 530, 1.03)
        self.save_team(preset, record.team, [])
        record.save()
        self.check_editor(preset, record.team)

    def claim(self):
        self.codex()
        pending = False
        retry_at = 0
        seen = False
        idle = 0
        for f in self.frames(48, "survey reward"):
            if self.words.codex in self.text(f, 11, 6, 302, 92) and self.codex_grid(f) is not None:
                if self.words.reward in self.text(f, 1700, 925, 1920, 1077):
                    idle = 0
                    if not seen and self.task.active_time() >= retry_at:
                        pending = True
                        retry_at = self.task.active_time() + 3
                        self.tap(1836, 975, 1.32)
                elif not pending or seen:
                    idle += 1
                    if idle >= 2:
                        return seen
            elif pending and self.reward_visible(f):
                if not seen:
                    items = self.task.ocr(box=self.region(610, 546, 1310, 638), frame=f, threshold=0.76)
                    self.task.logger.info(f"Survey | reward quantities {[b.name for b in items]}")
                    seen = True
                self.tap(960, 985, 1.1)

    def restore_labels(self):
        if self.names_before is not False:
            return
        for f in self.frames(6, "restore display names"):
            if not self.house(f):
                continue
            if not kb.names_on(f):
                return
            self.tap(543, 1013)
