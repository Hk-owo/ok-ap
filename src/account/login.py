"""在游戏登录页选择并核对账号。切号互斥和配置绑定由调用方负责。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from src.data.feature_list import FeatureList
from src.image.frame_processes import make_hsv_isolator
from src.image.hsv_config import HSVRange

if TYPE_CHECKING:
    from src.core.base_game_task import BaseGameTask


def _account_pattern(username: str) -> re.Pattern[str]:
    """按完整账号名匹配，手机号也接受游戏显示的四位星号遮挡。"""
    pattern = re.escape(username)
    if re.fullmatch(r"1[0-9]{10}", username):
        pattern += rf"|{username[:3]}[*＊]{{4}}{username[-4:]}"
    return re.compile(rf"^\s*(?:{pattern})\s*$")


def login_account(task: BaseGameTask, username: str) -> bool:
    """列表和选中栏都唯一匹配目标账号后点击登录，由宿主等待进入主界面。"""
    switch = task.find_one(FeatureList.account_switch) if task.find_one(FeatureList.login_in) else None
    if not switch:
        logout = task.find_one(FeatureList.login_out, mask_function=make_hsv_isolator(HSVRange.WHITE))
        if not logout:
            task.log_info(task.tr("请返回游戏登录页，等待切换账号。"), notify=True)
            logout = task.wait_feature(feature=FeatureList.login_out, time_out=120)
        if not logout or not task.active_and_send_mouse_delta(0, 0, activate=True, only_activate=True):
            return False
        task.click_at_box(logout)
        if not task.wait_click_feature(
            feature=FeatureList.confirm_button_2,
            settle_time=1,
            box=task.box_of_screen(0.5756, 0.6126, 0.5932, 0.6420),
        ):
            return False
        switch = task.wait_feature(feature=FeatureList.account_switch)
    if not switch:
        return False
    task.click_at_box(switch)
    identity = _account_pattern(username)
    matches = task.wait_ocr(
        match=identity,
        box=task.box_of_screen(0.3702, 0.5390, 0.604, 0.7178),
    )
    if not matches or len(matches) != 1:
        return False
    task.click_at_box(matches[0])
    if not (login := task.wait_feature(feature=FeatureList.login_in)):
        return False
    selected = task.wait_ocr(match=identity, box=task.box_of_screen(0.399, 0.431, 0.605, 0.522))
    if not selected or len(selected) != 1:
        return False
    task.click_at_box(login)
    return True
