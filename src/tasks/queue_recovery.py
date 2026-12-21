"""成员退出后的输入清理、现场复核和调度决策。这里不重发中断的游戏操作。"""

import math
import time

from ok import CannotFindException, FinishedException, TaskDisabledException, WaitFailedException
from ok.task.exceptions import CaptureBusyException, CaptureException

from src.core.base_mixin.map_mixin import MapLockedError, MapUnavailableError, WaypointLockedError
from src.core.base_mixin.runtime_mixin import FocusRecoveryFailed
from src.data.page import PageNotFoundError
from src.home.reading import HomeReadError
from src.interaction.game_interaction import GameInteraction
from src.interaction.key import InputReleaseError
from src.interaction.mouse import InputFocusError
from src.route.navigation import RouteFocusError, RouteNavigationError
from src.super_queue.model import PRODUCTION
from src.super_queue.scheduler import Done
from src.tasks.queue_members import InvalidMember, MemberSession, ReviewRequired

_STOP = (FinishedException, TaskDisabledException, InputReleaseError, ReviewRequired)
_PERMANENT = (InvalidMember, FileNotFoundError, MapLockedError, WaypointLockedError)
_SCREEN_ERRORS = (
    PageNotFoundError,
    RouteNavigationError,
    MapUnavailableError,
    HomeReadError,
    CannotFindException,
    WaitFailedException,
    TimeoutError,
    CaptureBusyException,
    CaptureException,
)


class MemberRecovery:
    """一次调度只提交一次结果。恢复输入可以继续、让位或结束本成员。"""

    def __init__(self, ctx: MemberSession):
        self.ctx = ctx
        self.host = ctx.host
        self.member = ctx.member
        self.run = ctx.run
        self.resumed = False

    def _release(self):
        device = self.ctx.device
        if isinstance(device, GameInteraction):
            device.release_inputs()
            if device.has_held_inputs:
                raise InputReleaseError("Game input is still held")

    def _check_review(self):
        if self.ctx.pending_review:
            raise ReviewRequired(self.ctx.pending_review)
        if self.member == PRODUCTION:
            with self.ctx.recovery():
                state = self.host._retry_storage(self.host.home_terminal.read)
            if state.uncertain:
                raise ReviewRequired(self.host.tr("上次开工结果不明，请核对生产槽后更新背包库存。"))

    def _restore(self, error):
        """任何成员都要先核实输入环境，不能重入的成员也可以安全交接。"""
        ctx = self.ctx
        ctx.check_target()
        if not isinstance(ctx.device, GameInteraction):
            raise error
        if isinstance(error, RouteFocusError):
            error = InputFocusError(str(error), hwnd=ctx.hwnd)
        if not error.hwnd or error.hwnd != ctx.hwnd:
            raise FocusRecoveryFailed(self.host.tr("游戏窗口或输入设备已变化，请重新连接。")) from error
        # 部分 OCR 后端会在分辨率变化时拒绝单帧。保留第一次诊断，在同一预算内换帧。
        reported = False

        def recognize(frame):
            nonlocal reported
            try:
                return self.host._known_screen(frame)
            except _STOP:
                raise
            except Exception:
                if not reported:
                    self.host.logger.exception("Could not recognize the game during input recovery")
                    reported = True
                return False

        self.host.recover_input_focus(error, recognize, time_out=self.host.start_ensure_main_timeout)
        ctx.elapsed()

    def _check_popup(self):
        """失败后的可选清理独立于成员重试。失焦后只在新帧仍有遮挡时操作。"""
        host = self.host
        with self.ctx.recovery():
            for _ in host.loop(time_out=3, yield_frame=False, raise_if_time_out=False):
                host.executor.check_enabled()
                self.ctx.check_target()
                try:
                    frame = host.next_frame()
                    host.executor.check_enabled()
                    self.ctx.check_target()
                    if frame is None or host.is_loading_screen(frame):
                        host.executor.sleep(0.1)
                        continue
                    if not host._handle_bond_level_up(frame):
                        return
                except _STOP:
                    self._release()
                    raise
                except InputFocusError as exc:
                    self._release()
                    self._restore(exc)
                    host.executor.sleep(0.5)
                except Exception as exc:
                    self._release()
                    host.logger.warning(f"Cannot check for bond level-up after member failure: {exc}")
                    return

    def _complete(self, result):
        ctx = self.ctx
        if ctx.pending_review:
            raise ReviewRequired(ctx.pending_review)
        if self.host.skip_id == self.run.id and self.member != PRODUCTION:
            result = Done("skipped")
        ctx.elapsed()
        try:
            ctx.queue.apply(self.run, result, time.time())
        except ValueError as exc:
            # 结果已返回，过期的唤醒时间等错误不能导致整次业务重放。
            ctx.queue.fail(self.run, time.time(), exc, retry=False)

    def _after_error(self, error) -> bool:
        """仅当本次执行可以立即重新进入才返回 True。其余路径提交一次调度结果或向外抛出。"""
        ctx = self.ctx
        host = self.host
        self._release()
        host.executor.check_enabled()
        self._check_review()
        ctx.check_target()

        focus = ctx.pending_focus
        if isinstance(error, InputFocusError) or (
            isinstance(error, RouteFocusError) and isinstance(ctx.device, GameInteraction)
        ):
            focus = error
        if focus is not None:
            self._restore(focus)
            if host.skip_id == self.run.id and self.member != PRODUCTION:
                self._complete(Done("skipped"))
                return False
            if ctx.result is not None:
                self._complete(ctx.result)
                return False
            if ctx.stalled:
                error = TimeoutError(host.tr("成员长时间没有进展。"))
            elif not self.resumed and ctx.replay_checkpoint is not None:
                ctx.checkpoint = self.run.checkpoint = ctx.replay_checkpoint
                self.resumed = True
                return True
        elif (
            isinstance(error, _SCREEN_ERRORS)
            and not isinstance(error, _PERMANENT)
            and self.member.kind != "order"
            and getattr(host._tasks.get(self.member.id), "needs_frame", True)
        ):
            self._check_popup()

        ctx.elapsed()
        retry = ctx.replay_checkpoint is not None and ctx.result is None
        if retry:
            self.run.checkpoint = ctx.replay_checkpoint
        ctx.queue.fail(self.run, time.time(), error, retry=retry, permanent=isinstance(error, _PERMANENT))
        return False

    def execute(self):
        # 只有安全入口可原地恢复一次。再次中断交回普通退避策略。
        for _ in self.host.loop(time_out=math.inf, yield_frame=False):
            self.host.executor.check_enabled()
            if self.resumed:
                self.ctx.check_target()
            with self.ctx.bind_host():
                try:
                    self.ctx.check()
                    result = self.host._execute(self.ctx)
                except _STOP:
                    self._release()
                    raise
                except Exception as exc:
                    self.host.logger.exception(f"Queue member {self.member.id} interrupted")
                    if self._after_error(exc):
                        continue
                else:
                    if isinstance(self.ctx.device, GameInteraction) and self.ctx.device.has_held_inputs:
                        self._release()
                    if self.ctx.pending_focus is not None:
                        self._check_review()
                        self._restore(self.ctx.pending_focus)
                    self._complete(result)
                return
