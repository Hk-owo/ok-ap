"""核心 Mixin 的静态类型宿主协议（仅 TYPE_CHECKING 使用，不参与运行时 MRO）。"""

from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ok import BaseTask

    from src.data.lang import LangAccessor
    from src.data.page import Page
    from src.interaction.screen_position import ScreenPosition

    class TaskMixinBase(BaseTask):
        """供 BaseGameTask 的核心 Mixin 在类型检查时继承的宿主声明。"""

        config: dict[str, Any]
        current_user: str
        support_multi_account: bool
        default_config_group: dict[str, Any]
        box: ScreenPosition
        lang: LangAccessor
        once_sleep_time: float

        def active_time(self) -> float: ...
        def loop(
            self,
            time_out: float = 10.0,
            yield_frame: bool = True,
            raise_if_time_out: bool | Exception | type[Exception] = True,
        ) -> Generator[Any, None, None]: ...
        def get_feature_by_resolution(self, base_name: str) -> Any: ...
        def get_game_hwnd(self) -> int | None: ...
        def is_loading_screen(self, frame: Any = None) -> bool: ...
        def ui_page_appear(self, page: Page | str) -> bool: ...
        def ui_goto(
            self,
            destination: Page | str,
            time_out: float = 30.0,
            interval: float | None = None,
            page_not_found_tolerance: float = 3.0,
        ) -> bool: ...
        def ui_ensure(self, page: Page | str, time_out: float = 30.0) -> bool: ...
        def click(self, x: Any = -1, *args: Any, **kwargs: Any) -> Any: ...
        def click_at(self, *args: Any, **kwargs: Any) -> Any: ...
        def click_with_alt(self, *args: Any, **kwargs: Any) -> Any: ...
        def safe_back(self, *args: Any, **kwargs: Any) -> Any: ...
        def find_button(self, *args: Any, **kwargs: Any) -> Any: ...
        def wait_stable(self, *args: Any, **kwargs: Any) -> Any: ...
else:
    TaskMixinBase = object
