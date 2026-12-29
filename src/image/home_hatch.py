"""孵化桩的五列蛋架和右页预览。以 1920×1080 客户区为基准。"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.image.home_items import crop, reference_frame

_COLUMNS = (586, 713, 840, 967, 1094)
_FIRST_ROW = 244
_ROW_HEIGHT = 148.5
_TRACK_HEIGHT = 742


def queue_slot_occupied(frame, index: int) -> bool:
    """左侧四格从上到下排列。空位是暗灰色水印，放入后才会出现明亮的蛋或巢。"""
    y = 600 + index * 99
    slot = crop(frame, 225 / 1920, (y - 27) / 1080, 285 / 1920, (y + 27) / 1080)
    return bool((slot[:, :, :3].max(axis=2) > 130).mean() > 0.10)


@dataclass(frozen=True, slots=True)
class Egg:
    x: int
    y: int
    special: bool
    busy: bool
    index: int


def _straw(frame, x):
    # 巢右下方伸出的两根麦秆不受蛋壳颜色、选中光效和状态条遮挡。
    b, g, r = cv2.split(frame[:, x + 32 : x + 45].astype(np.int16))
    return ((r > 185) & (g > 135) & (b < 160) & (r - b > 75)).sum(axis=1)


def _read_egg(frame, x, y, index):
    # 右上角的星彩标志含蓝紫色尖角。也排除角上出现其他图案的蛋。
    corner = frame[y - 52 : y - 29, x + 19 : x + 45]
    blue = cv2.subtract(corner[:, :, 0], corner[:, :, 2])
    special = np.count_nonzero(blue > 10) > 15 or corner.std() > 16

    # 本桩才显示绿色「孵化中」、橙色「队列中」和左上角完成勾。
    band = cv2.cvtColor(frame[y + 23 : y + 39, x - 35 : x + 33], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(band, np.array([33, 100, 115]), np.array([57, 255, 220]))
    orange = cv2.inRange(band, np.array([10, 142, 225]), np.array([24, 255, 255]))
    tick = cv2.inRange(frame[y - 52 : y - 26, x - 47 : x - 22], np.array([75, 155, 0]), np.array([220, 240, 105]))
    busy = cv2.countNonZero(cv2.bitwise_or(green, orange)) > 350 or cv2.countNonZero(tick) > 12

    return Egg(x, y, bool(special), busy, index)


def visible_eggs(frame) -> list[Egg]:
    """任一列的巢都能定位行，再逐格核实，兼容滚动后不完整的首尾行。"""
    frame = reference_frame(frame)
    # 滑块移动一个自身高度，列表滚过一屏。用巢的实际纵坐标补齐非整行滚动。
    thumb = _scroll_thumb(frame)
    offset = thumb[0] * _TRACK_HEIGHT / thumb[1] if thumb else 0
    columns = [_straw(frame, x) for x in _COLUMNS]
    lines = np.flatnonzero(np.max(columns, axis=0) > 4)
    eggs = []
    for pair in np.split(lines, np.flatnonzero(np.diff(lines) > 5) + 1):
        if len(pair) < 4:
            continue
        y = int(pair[-1]) - 52
        if not 230 <= y <= 860:
            continue
        row = round((offset + y - _FIRST_ROW) / _ROW_HEIGHT)
        for col, (x, straw) in enumerate(zip(_COLUMNS, columns, strict=True)):
            if straw[y + 41 : y + 55].sum() >= 24:
                eggs.append(_read_egg(frame, x, y, row * len(_COLUMNS) + col))
    return eggs


def _scroll_thumb(frame) -> tuple[int, int] | None:
    # 只取滑块中间两列。缩放后的边缘会混入底色，使末页滑块高度少算一两个像素。
    track = frame[193 : 193 + _TRACK_HEIGHT, 1200:1202, 1]
    gray = track.mean(axis=1)
    thumb = np.flatnonzero((gray > 165) & (gray < 190))
    return (int(thumb[0]), int(thumb[-1] - thumb[0]) + 1) if len(thumb) > 8 else None


def scroll_position(frame) -> int | None:
    """返回滑块上缘。没有滚动条时列表只有一屏。"""
    thumb = _scroll_thumb(reference_frame(frame))
    return thumb[0] if thumb else None


def special_egg_preview(frame) -> bool:
    """右页特殊蛋的说明上方有蓝紫色资质标签，普通蛋在此处没有彩色标签。"""
    badge = reference_frame(frame)[435:464, 1254:1332]
    return bool(np.count_nonzero(cv2.subtract(badge[:, :, 0], badge[:, :, 2]) > 20) > 200)
