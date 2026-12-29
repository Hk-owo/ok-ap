"""从角色列表依次赠礼。同一种礼物合并提交，逐批核对余量和牵绊。"""

from functools import partial

from src.combat.team_manager import team_manager
from src.core.base_game_task import BaseGameTask
from src.data.gifts import Gift, Recipient, choose_gift, gift_quantity, recipients
from src.data.page import page_main, page_menu
from src.gui.gift_editor import GiftEditor
from src.home.reading import recognize
from src.icons import Icons
from src.image import gifts as ui
from src.image.combat_hud import hud_crop
from src.image.stability import RegionSettle, changed_pixel_ratio
from src.interaction.cloud_game import CloudInteraction


class _Stable:
    """相同判据在连续新帧上成立，过渡和未知画面会重置计时。"""

    def __init__(self):
        self.value = None
        self.since = 0.0

    def seen(self, value, now, duration=0.18):
        if value != self.value:
            self.value = value
            self.since = now
            return False
        return now - self.since >= duration


class GiftTask(BaseGameTask):
    sub_task_config_name = "GiftTask"
    sub_task_default_config = {"送礼名单": []}
    ensure_main_on_start = False
    suspend_trigger_tasks = True
    scroll_cursor_delay = 0.06

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "自动送礼"
        self.icon = Icons.Task
        self.description = self.tr("按名单从上到下送礼。默认只送带爱心的礼物，跳过牵绊已满的角色。")
        self.default_config.update(self.sub_task_default_config)
        self.config_type["送礼名单"] = {"editor_factory": GiftEditor.from_form}

    def _click(self, frame, x, y):
        self.click(round(x * frame.shape[1] / 1920), round(y * frame.shape[0] / 1080), down_time=0.05)

    def _blocked(self, frame):
        return frame is None or self.is_loading_screen(frame) or self._handle_bond_level_up(frame)

    def _bond(self, frame, center):
        return ui.parse_bond(*recognize(self, ui.bond_strips(frame, center)))

    def _tray(self, frame):
        return ui.read_tray(frame, partial(recognize, self))

    def _navigate(self, character: str | None) -> ui.Bond | None:
        """找到目标并从它的详情页进入赠礼。没有目标时退回主界面。"""
        expected = None
        stable = _Stable()
        next_input = 0.0
        direction = 1
        settle = None
        unchanged = 0
        for frame in self.loop(time_out=45):
            if self._blocked(frame):
                stable = _Stable()
                if settle is not None:
                    settle.reset_baseline()
                continue
            now = self.active_time()
            if ui.gift_visible(frame):
                stable = _Stable()
                if expected is not None:
                    if (ui.invitation(frame) or self._tray(frame) is not None) and self._bond(
                        frame, ui.GIFT_FLOWER
                    ) == expected:
                        return expected
                    continue
                # 启动时已在赠礼页或上一位已完成，必须先退回核实头像。
                if now >= next_input and (ui.invitation(frame) or self._tray(frame) is not None):
                    self.send_key("esc")
                    next_input = self.active_time() + 0.45
                continue
            if ui.details_visible(frame):
                if character is None:
                    if now >= next_input:
                        self.send_key("esc")
                        next_input = self.active_time() + 0.55
                    continue
                column = hud_crop(frame, 61, 128, 102, 952)
                if settle is not None:
                    if not settle.update(column, now):
                        continue
                    moved = changed_pixel_ratio(settle.before, column, pixel_threshold=24) >= 0.22
                    unchanged = 0 if moved else unchanged + 1
                    settle = None
                match = ui.find_portrait(frame, character)
                if match is not None:
                    y, selected = match
                    unchanged = 0
                    if not stable.seen(match, now, 0.45 if selected else 0.18) or now < next_input:
                        continue
                    if not selected:
                        expected = None
                        self._click(frame, 81, y)
                    elif ui.flower(frame, ui.DETAIL_FLOWER):
                        bond = self._bond(frame, ui.DETAIL_FLOWER)
                        if bond is None:
                            continue
                        if bond.level == 10:
                            return None
                        expected = bond
                        self._click(frame, *ui.DETAIL_FLOWER)
                    else:
                        continue
                    next_input = self.active_time() + 0.65
                    continue
                expected = None
                stable = _Stable()
                if now < next_input:
                    continue
                # 头像列没有滚动条。先向上找，再向下扫。连续多次核验原列未动才换向。
                if unchanged >= 3:
                    if direction < 0:
                        self.log_info(f"Gift recipient not found: {character}")
                        return None
                    direction = -1
                    unchanged = 0
                self.scroll(0.042, 0.5, direction * 14, step=3, step_sleep=0.04)
                settle = RegionSettle(column, self.active_time(), min_wait=0.55, max_settle_ratio=0.12)
                continue
            stable = _Stable()
            settle = None
            if self._ui_page_appear_in_frame(page_main, frame):
                if character is None:
                    return None
                if now >= next_input:
                    self.send_key("c", down_time=0.08)
                    next_input = self.active_time() + 0.85
            elif now >= next_input and self._ui_page_appear_in_frame(page_menu, frame):
                if character is None:
                    self.send_key("esc")
                else:
                    self._click(frame, 1783, 54)
                next_input = self.active_time() + 0.8
        return None

    def _give_batch(self, recipient: Recipient, bond: ui.Bond, limit: int) -> tuple[ui.Tray, int] | None:
        """返回核验后的赠礼栏和已送份数。当前角色次数耗尽或没有合适的礼物时返回 None。"""
        stable = _Stable()
        next_input = 0.0
        scanning = False
        scanned = False
        best = None
        daily = None
        options = set()
        focus_clicks = 0
        for frame in self.loop(time_out=35):
            if self._blocked(frame) or not ui.gift_visible(frame):
                stable = _Stable()
                continue
            now = self.active_time()
            if ui.invitation(frame):
                if now >= next_input and self._bond(frame, ui.GIFT_FLOWER) == bond:
                    self._click(frame, 1498, 586)
                    next_input = self.active_time() + 0.55
                stable = _Stable()
                scanning = scanned = False
                best = None
                options.clear()
                focus_clicks = 0
                continue
            tray = self._tray(frame)
            if tray is None or tray.bond != bond or (daily is not None and daily != tray.daily):
                stable = _Stable()
                continue
            if not stable.seen(tray, now, 1.0 if tray.empty else 0.18) or now < next_input:
                continue
            daily = tray.daily
            if not daily:
                return None
            if tray.empty:
                return tray, 0
            # 长列表左右两端会裁掉一部分卡片。先回到开头，逐屏比较，再重定位目标。
            if not scanning and not tray.left:
                step = -6
            else:
                scanning = True
                choice = choose_gift(tray.gifts, recipient, bond.level, bond.remaining)
                if not scanned:
                    options.update(g.points for g in tray.gifts if g.eligible(recipient))
                    candidates = tuple(g for g in (best, choice) if g is not None)
                    best = choose_gift(candidates, recipient, bond.level, bond.remaining)
                    scanned = tray.right or (bond.level < 9 and best is not None)
                if not scanned:
                    step = 6
                elif best is None:
                    return None
                elif choice is None or choice.points != best.points:
                    step = -6
                elif tray.selected != choice.x:
                    self._click(frame, choice.x, 965)
                    focus_clicks = 0
                    stable = _Stable()
                    next_input = self.active_time() + 0.45
                    continue
                elif tray.quantity is not None:
                    quantity = gift_quantity(choice, limit, daily, bond.level, bond.remaining, options)
                    if tray.quantity == quantity and not tray.quantity_selected:
                        return self._submit(frame, recipient, tray, choice), quantity
                    if tray.quantity_selected:
                        # 聚焦后全选旧数字。若漏输一位，下一轮重新聚焦并覆盖整个字段。
                        if tray.quantity != quantity:
                            for digit in str(quantity):
                                self.send_key(digit, after_sleep=0.04)
                        self.send_key("enter")
                        focus_clicks = 0
                    elif quantity == 1:
                        self._click(frame, choice.x - 130, 850)  # MIN
                    elif isinstance(self.executor.interaction, CloudInteraction) or focus_clicks >= 3:
                        # 云端输入法或未能全选时，按当前读数逐步调整。
                        self._click(frame, choice.x + (89 if tray.quantity < quantity else -89), 850)
                    else:
                        self._click(frame, choice.x, 850)
                        focus_clicks += 1
                    stable = _Stable()
                    next_input = self.active_time() + 0.45
                    continue
                else:
                    continue
            # 赠礼横栏的正向滚轮向右，和角色纵栏方向不同。
            self.scroll(0.55, 0.9, step, step=2, step_sleep=0.05)
            next_input = self.active_time() + 0.55
            stable = _Stable()
        return None

    def _submit(self, frame, recipient: Recipient, before: ui.Tray, gift: Gift) -> ui.Tray:
        quantity = before.quantity
        if (
            quantity is None
            or not 1 <= quantity <= min(recipient.limit, before.daily, gift.stock)
            or before.quantity_selected
            or before.selected != gift.x
            or gift not in before.gifts
            or not gift.eligible(recipient)
        ):
            raise ValueError("Invalid gift quantity or selection")
        name = self.tr(team_manager.factory.display_msgid(recipient.character))
        record = f"{name} +{gift.points} × {quantity} ({gift.stock}, {before.daily}/10)"
        self.log_info(f"Submitting gift: {record}")
        review = self.tr("送礼结果待核对")
        ctx = vars(self).get("queue_context")
        if ctx:
            ctx.pending_review = f"{review} · {record}"
        try:
            after = self._send_and_verify(frame, before, gift, quantity)
        except Exception:
            self.info_set(review, record)
            raise
        if ctx:
            ctx.pending_review = ""
            ctx.progress()
        return after

    def _send_and_verify(self, frame, before: ui.Tray, gift: Gift, quantity: int) -> ui.Tray:
        """原选中项、库存、数量和进度保持不变才允许补发。任何生效迹象都结束重试。"""
        x = gift.x
        points = gift.points * quantity
        icon = hud_crop(frame, x - 40, 920, x + 40, 992).copy()
        review = self.tr("送礼结果待核对")
        self._click(frame, x + 189, 850)
        next_input = self.active_time() + 2.0
        can_retry = True
        stable = _Stable()
        for frame in self.loop(time_out=20, raise_if_time_out=TimeoutError(review)):
            if frame is None:
                stable = _Stable()
                continue
            if self._blocked(frame) or not ui.gift_visible(frame):
                can_retry = False
                stable = _Stable()
                continue
            now = self.active_time()
            if ui.invitation(frame):
                can_retry = False
                stable = _Stable()
                if now >= next_input:
                    self._click(frame, 1498, 586)
                    next_input = self.active_time() + 0.6
                continue
            tray = self._tray(frame)
            if tray is None:
                can_retry = False
                stable = _Stable()
                continue
            if tray != before or changed_pixel_ratio(icon, hud_crop(frame, x - 40, 920, x + 40, 992)) > 0.15:
                can_retry = False
            if not stable.seen(tray, now, 1.0 if tray.empty else 0.18):
                continue
            if tray.daily == before.daily - quantity and before.bond.gained(points, tray.bond):
                return tray
            if can_retry and now >= next_input:
                self._click(frame, x + 189, 850)
                next_input = self.active_time() + 2.0
        raise TimeoutError(review)

    def run(self):
        plan = recipients(self._sub_task_cfg("送礼名单"))
        if not plan:
            self.info_set(self.tr("送礼名单"), self.tr("请先添加要送礼的角色。"))
            return
        total = 0
        for recipient in plan:
            bond = self._navigate(recipient.character)
            if ctx := vars(self).get("queue_context"):
                ctx.progress()
            if bond is None:
                continue
            remaining = recipient.limit
            while remaining > 0:
                batch = self._give_batch(recipient, bond, remaining)
                if batch is None:
                    break
                tray, sent = batch
                if sent:
                    remaining -= sent
                    total += sent
                    self.info_set(self.tr("已送礼次数"), total)
                    self.log_info(f"Gift delivered: {recipient.character} × {sent}, {tray.bond}, {tray.daily}/10")
                # 今日次数按角色计算，库存才是全名单共享的。
                if tray.empty:
                    self._navigate(None)
                    return
                if not tray.daily or tray.bond.level == 10:
                    break
                bond = tray.bond
        self._navigate(None)
