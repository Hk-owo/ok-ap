"""Home harvest and level-up dialog handling."""

from ok import TaskDisabledException

from src.data.feature_list import FeatureList
from src.data.page import page_home
from src.image.frame_processes import local_contrast_map


def _find_levelup_popup(task, frame):
    """以经验条缎带的左折角识别升级弹窗，避开与收获页共用的变色徽章。"""
    if frame is None:
        return None
    name = task.get_feature_by_resolution(FeatureList.home_levelup_popup)
    templates = task.executor.feature_set
    feature = templates.get_feature_by_name(frame, name)
    if feature is None:
        return None
    return task.find_one(
        name,
        frame=frame,
        box=templates.get_box_by_name(frame, name).scale(1.5),
        template=local_contrast_map(feature.mat),
        frame_processor=local_contrast_map,
        threshold=0.70,
    )


_CLAIM_FEATURES = (
    FeatureList.home_building_claim,
    FeatureList.home_ranch_claim,
)
_CLAIM_RESULT_TIMEOUT = 5.0


def claim_home(task, *, features=_CLAIM_FEATURES):
    """Claim each selected harvest spot once using the caller’s active clock."""
    frame = task.next_frame()
    if not _find_levelup_popup(task, frame):
        # 建筑管理列表不在页面导航中，收菜前先退出列表。
        if frame is not None and task.find_one(FeatureList.home_building_check, frame=frame):
            task.send_key("esc", after_sleep=0)
        # Keep harvest navigation at the daily task's pace even for fast order scans.
        if not task.ui_goto(page_home, interval=1.5):
            raise TaskDisabledException()

    attempted = set()
    confirmed = False
    waiting_for_result = False
    home_since = None
    for frame in task.loop(10 + len(features) * _CLAIM_RESULT_TIMEOUT):
        if frame is None:
            home_since = None
            continue

        if _find_levelup_popup(task, frame):
            task.click(task.safe_box)
        elif close := task.find_one(FeatureList.home_claim_cross, frame=frame):
            confirmed |= waiting_for_result
            task.click(close)
            waiting_for_result = False
        elif not task.find_one(FeatureList.home_kibo_manage, frame=frame):
            home_since = None
            continue
        else:
            now = task.active_time()
            if home_since is None:
                home_since = now
            home_elapsed = now - home_since
            # 过场和升级弹窗都不代表已收获。仅当家园持续可见且一直没有结果时才跳过该位置。
            if waiting_for_result and home_elapsed < _CLAIM_RESULT_TIMEOUT:
                continue

            for feature in features:
                if feature in attempted:
                    continue
                if target := task.find_one(feature, frame=frame):
                    task.click(target)
                    attempted.add(feature)
                    waiting_for_result = True
                    break
            else:
                if home_elapsed >= 1:
                    return confirmed
                continue

        task.sleep(0.1)
        home_since = None
