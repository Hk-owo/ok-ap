"""队伍轴的匹配和冲突报告。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .base import TeamAxis
from .teams import TEAM_AXIS_CLASSES

if TYPE_CHECKING:
    from src.char.behavior import BaseBehavior
    from src.combat.combat import Combat


@dataclass(frozen=True)
class AxisLoadError:
    """单个队伍轴文件导入或匹配失败记录。"""

    module: str
    error: str


@dataclass(frozen=True)
class AxisConflict:
    """队伍轴静态或运行时冲突记录。"""

    kind: str
    axes: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class AxisResolution:
    """单场战斗匹配队伍轴的结果与冲突报告。"""

    matched: tuple[TeamAxis, ...]
    conflicts: tuple[AxisConflict, ...]
    load_errors: tuple[AxisLoadError, ...]


def resolve_team_axes_with_report(
    combat: Combat,
    behaviors: dict[int, BaseBehavior],
) -> AxisResolution:
    """解析命中当前配队的队伍轴，并返回静态/运行时冲突与加载异常报告。"""
    conflicts: list[AxisConflict] = []
    load_errors: list[AxisLoadError] = []
    matched: list[TeamAxis] = []

    for axis_cls in TEAM_AXIS_CLASSES:
        try:
            is_match = bool(axis_cls.matches(combat, behaviors))
        except Exception as exc:
            load_errors.append(
                AxisLoadError(module=axis_cls.source_name(), error=f"matches() 异常 {type(exc).__name__}: {exc}")
            )
            continue
        if not is_match:
            continue
        matched.append(axis_cls(combat, behaviors))

    matched.sort(
        key=lambda a: (
            -a.priority,
            a.effective_id(),
            a.__class__.__module__,
        )
    )

    if len(matched) >= 2:
        top_prio = matched[0].priority
        top_group = [a for a in matched if a.priority == top_prio]
        if len(top_group) >= 2:
            labels = tuple(a.label() for a in top_group)
            conflicts.append(
                AxisConflict(
                    kind="same_priority_match",
                    axes=labels,
                    detail=f"同最高优先级({top_prio})同时命中多个队伍轴：{' <-> '.join(labels)}",
                )
            )

    return AxisResolution(
        matched=tuple(matched),
        conflicts=tuple(conflicts),
        load_errors=tuple(load_errors),
    )


def format_axis_issues(
    conflicts: Sequence[AxisConflict],
    load_errors: Sequence[AxisLoadError],
) -> tuple[str, str]:
    """生成面板简短摘要和完整 ERROR 日志正文。"""
    parts: list[str] = []
    short_items: list[str] = []
    for conflict in conflicts:
        parts.append(f"[{conflict.kind}] {conflict.detail}")
        short_items.append(" vs ".join(conflict.axes))
    for err in load_errors:
        parts.append(f"[load_error] {err.module}: {err.error}")
        short_items.append(f"{err.module} 加载失败")
    summary = "；".join(short_items)
    if len(summary) > 120:
        summary = summary[:117] + "..."
    detail = "队伍轴冲突或加载异常：" + " | ".join(parts)
    return summary, detail


class AxisCoordinator:
    """统一管理队伍轴解析、同优先级仲裁与冲突面板上报（从 DefaultScheduler 解耦）。"""

    def __init__(self, combat: Combat) -> None:
        self.combat = combat
        self.axes: list[TeamAxis] = []
        self.conflicts: tuple[AxisConflict, ...] = ()
        self.load_errors: tuple[AxisLoadError, ...] = ()
        self._reported_keys: set[tuple[str, tuple[str, ...]]] = set()
        self.panel_active: bool = False

    def report_issues(self, conflicts: Sequence[AxisConflict], load_errors: Sequence[AxisLoadError]) -> None:
        existing_c = list(self.conflicts)
        for c in conflicts:
            if c not in existing_c:
                existing_c.append(c)
        self.conflicts = tuple(existing_c)

        existing_e = list(self.load_errors)
        for e in load_errors:
            if e not in existing_e:
                existing_e.append(e)
        self.load_errors = tuple(existing_e)

        if not self.conflicts and not self.load_errors:
            if self.panel_active:
                self.combat.task.info_set("队伍轴冲突", "")
                self.panel_active = False
            return

        new_keys = [
            key
            for key in (
                *((c.kind, c.axes) for c in self.conflicts),
                *(("load_error", (e.module,)) for e in self.load_errors),
            )
            if key not in self._reported_keys
        ]
        if new_keys:
            self._reported_keys.update(new_keys)
            summary, detail = format_axis_issues(self.conflicts, self.load_errors)
            self.combat.task.info_set("队伍轴冲突", summary)
            self.panel_active = True
            if hasattr(getattr(self.combat.task, "executor", None), "nullable_frame"):
                self.combat.task.log_error(detail, notify=True)
            else:
                self.combat.task.logger.error(detail)

    def resolve(self, behaviors: dict[int, BaseBehavior]) -> list[TeamAxis]:
        self.conflicts = ()
        self.load_errors = ()
        res = resolve_team_axes_with_report(self.combat, behaviors)
        if any(c.kind == "same_priority_match" for c in res.conflicts) and res.matched:
            top_prio = res.matched[0].priority
            self.axes = [axis for axis in res.matched if axis.priority != top_prio]
        else:
            self.axes = list(res.matched)
        self.report_issues(res.conflicts, res.load_errors)
        return self.axes

    def select(self, conflict_kind: str, extractor):
        candidates = [(ax.priority, ax, val) for ax in self.axes if (val := extractor(ax)) is not None]
        if not candidates:
            return None
        top_prio = max(item[0] for item in candidates)
        top_group = [item for item in candidates if item[0] == top_prio]
        if len(top_group) == 1:
            return top_group[0][2]
        labels = tuple(item[1].label() for item in top_group)
        self.report_issues(
            (
                AxisConflict(
                    conflict_kind,
                    labels,
                    f"同优先级({top_prio})多个队伍轴同时返回了 {conflict_kind}：{' <-> '.join(labels)}",
                ),
            ),
            (),
        )
        return None
