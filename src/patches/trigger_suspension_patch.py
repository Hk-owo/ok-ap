"""ok-script 3.0.36 触发任务临时停用补丁。

在运行声明 ``suspend_trigger_tasks = True`` 的一次性任务（如一键日常、超级队列）期间：
1. 任务入队为下一项可执行任务时立即临时停用全部触发任务，中断当前正在运行的触发任务；
2. 任务进入 ``_prepare_task_for_run`` 时接管停用令牌，覆盖启动前 ``ensure_main`` 阶段；
3. 运行期间屏蔽外部对触发任务的 ``enable()`` 调用，并同步刷新界面开关；
4. 临时停用与恢复均不改写 ``config['_enabled']``，避免异常退出或完成后退出丢失用户开关；
5. 任务正常结束、异常、手动停止、退出前或排队取消后，在 ``_finish_task`` / ``disable`` 恢复原状态。

升级 ok-script 前复核 BaseTask、TriggerTask 与 TaskExecutor 契约。
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Protocol, cast

from ok import Logger
from ok.core.events import EventSignal, communicate

from src.core.trigger_suspension import (
    is_internal_trigger_restore,
    is_internal_trigger_suspend,
    is_triggers_suspended,
    resume_triggers,
    set_trigger_suspension_patch_active,
    should_suspend_triggers,
    suspend_triggers,
)

logger = Logger.get_logger(__name__)

_PATCH_INSTALLED = False


class _TaskEventBus(Protocol):
    task: EventSignal
    notification: EventSignal


class _PatchableBaseTask(Protocol):
    disable: Callable[..., object]


class _PatchableTriggerTask(Protocol):
    enable: Callable[..., object]
    disable: Callable[..., object]


class _PatchableTaskExecutor(Protocol):
    enqueue_onetime_task: Callable[..., bool]
    _prepare_task_for_run: Callable[..., object]
    _finish_task: Callable[..., object]


def _require_upstream_contract(BaseTask, TriggerTask, TaskExecutor) -> None:
    missing_base = [name for name in ("disable",) if not hasattr(BaseTask, name)]
    if missing_base:
        raise RuntimeError(f"trigger_suspension_patch missing BaseTask attrs: {missing_base}")
    missing_trigger = [name for name in ("enable", "disable") if not hasattr(TriggerTask, name)]
    if missing_trigger:
        raise RuntimeError(f"trigger_suspension_patch missing TriggerTask attrs: {missing_trigger}")
    executor_required = ("enqueue_onetime_task", "_prepare_task_for_run", "_finish_task")
    missing_executor = [name for name in executor_required if not hasattr(TaskExecutor, name)]
    if missing_executor:
        raise RuntimeError(f"trigger_suspension_patch missing TaskExecutor attrs: {missing_executor}")


def _is_next_onetime_task(executor, task, trigger_task_cls) -> bool:
    current = getattr(executor, "current_task", None)
    if current is not None and not isinstance(current, trigger_task_cls):
        return False
    lock = getattr(executor, "lock", None)
    if lock is not None:
        with lock:
            queue = list(getattr(executor, "onetime_task_queue", ()))
    else:
        queue = list(getattr(executor, "onetime_task_queue", ()))
    first_enabled = next((queued for queued in queue if getattr(queued, "enabled", False)), None)
    return first_enabled is task


def install_trigger_suspension_patch():
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from ok.task.task import BaseTask, TriggerTask
    from ok.task.TaskExecutor import TaskExecutor

    _require_upstream_contract(BaseTask, TriggerTask, TaskExecutor)

    original_base_disable = BaseTask.disable
    original_trigger_enable = TriggerTask.enable
    original_trigger_disable = TriggerTask.disable
    original_enqueue = TaskExecutor.enqueue_onetime_task
    original_prepare = TaskExecutor._prepare_task_for_run
    original_finish = TaskExecutor._finish_task

    @wraps(original_trigger_enable)
    def trigger_enable(self):
        if is_internal_trigger_restore(self):
            if not self._enabled:
                self._enabled = True
                wake = getattr(getattr(self, "executor", None), "_wake_executor", None)
                if callable(wake):
                    wake()
                logger.info(f"restored trigger task {self}")
            cast(_TaskEventBus, communicate).task.emit(self)
            return
        if is_triggers_suspended(getattr(self, "executor", None)):
            logger.info(f"blocked enabling trigger task {self} while triggers are suspended")
            bus = cast(_TaskEventBus, communicate)
            bus.task.emit(self)
            tr = getattr(self, "tr", None)
            message = tr("请先停止正在运行的任务。") if callable(tr) else "请先停止正在运行的任务。"
            bus.notification.emit(message, getattr(self, "name", ""), True, False, None, None, None)
            return
        return original_trigger_enable(self)

    @wraps(original_trigger_disable)
    def trigger_disable(self):
        if is_internal_trigger_suspend(self):
            return original_base_disable(self)
        return original_trigger_disable(self)

    @wraps(original_base_disable)
    def base_disable(self):
        result = original_base_disable(self)
        if not isinstance(self, TriggerTask) and should_suspend_triggers(self):
            executor = getattr(self, "executor", None)
            if (
                executor is not None
                and not getattr(self, "running", False)
                and getattr(executor, "current_task", None) is not self
            ):
                resume_triggers(executor, ("queued", id(self)))
        return result

    @wraps(original_enqueue)
    def enqueue_onetime_task(self, task):
        queued = original_enqueue(self, task)
        if (
            queued
            and getattr(task, "enabled", False)
            and should_suspend_triggers(task)
            and _is_next_onetime_task(self, task, TriggerTask)
        ):
            suspend_triggers(self, ("queued", id(task)))
        return queued

    @wraps(original_prepare)
    def prepare_task_for_run(self, is_trigger_task):
        if not is_trigger_task:
            task = getattr(self, "current_task", None)
            if should_suspend_triggers(task):
                suspend_triggers(self, ("run", id(task)))
                resume_triggers(self, ("queued", id(task)))
        return original_prepare(self, is_trigger_task)

    @wraps(original_finish)
    def finish_task(self, task, is_trigger_task):
        try:
            return original_finish(self, task, is_trigger_task)
        finally:
            if not is_trigger_task and should_suspend_triggers(task):
                resume_triggers(self, ("run", id(task)))
                resume_triggers(self, ("queued", id(task)))

    cast(_PatchableBaseTask, BaseTask).disable = base_disable
    cast(_PatchableTriggerTask, TriggerTask).enable = trigger_enable
    cast(_PatchableTriggerTask, TriggerTask).disable = trigger_disable

    target_executor = cast(_PatchableTaskExecutor, TaskExecutor)
    target_executor.enqueue_onetime_task = enqueue_onetime_task
    target_executor._prepare_task_for_run = prepare_task_for_run
    target_executor._finish_task = finish_task

    set_trigger_suspension_patch_active(True)
    _PATCH_INSTALLED = True
    logger.info("trigger_suspension_patch installed")
