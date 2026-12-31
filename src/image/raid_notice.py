"""家园操作共用的左侧「危机讨伐」通知识别。"""

from ok import Box

from src.image.button_detector import ButtonDetector, ButtonThresholds

# 半透明倒计时条叠在背包分类栏上时，部分底色亮度只有 204。
# 数字集中在中央一行，排除活动页跨出上下边缘的文字和物品图标。
_NOTICE_TIMER = ButtonDetector(
    ButtonThresholds.for_light_button(
        text_upper=(180, 100, 180),
        backdrop_lower=(0, 0, 195),
        min_backdrop_ratio=0.78,
        center_x_range=(0.05, 0.95),
        min_center_ratio=0.80,
        min_band_aspect=3,
        max_band_density=0.65,
    )
)


def raid_notice_visible(frame) -> bool:
    height, width = frame.shape[:2]
    timer = Box(round(0.070 * width), round(0.540 * height), to_x=round(0.127 * width), to_y=round(0.570 * height))
    return _NOTICE_TIMER.find(frame, timer) is not None
