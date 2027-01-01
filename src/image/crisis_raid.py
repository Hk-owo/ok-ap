"""危机讨伐册的可见行和钥石图标。坐标使用 1920×1080 的逻辑像素。"""

from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from src.data.crisis_raid import RaidGrade
from src.image.combat_hud import hud_crop


def _bands(rows):
    ys = np.flatnonzero(rows)
    if len(ys):
        yield from np.split(ys, np.flatnonzero(np.diff(ys) > 2) + 1)


def difficulty_rows(frame, selected: int | None = None) -> dict[int, int]:
    """用选中等级的 Lv. 标签对齐可见行。完整显示五行时也能按首个数字的宽度判别。"""
    strip = hud_crop(frame, 40, 170, 151, 880)
    ink = cv2.inRange(strip, (0, 0, 0), (146, 136, 152)) > 0
    rows = []
    labels = []
    for band in _bands(ink.sum(axis=1) >= 2):
        columns = np.flatnonzero(ink[band].any(axis=0))
        width = columns[-1] - columns[0] + 1
        if 26 <= len(band) <= 35 and 6 <= width <= 52:
            rows.append((170 + round(band.mean()), width))
        elif 18 <= len(band) <= 26 and 77 <= width <= 95:
            labels.append(170 + round(band.mean()))
    # 退本时游戏会把选中项滚到中间，边缘可能只露出一部分数字。
    if selected and len(labels) == 1 and len(rows) >= 2:
        origin = labels[0] - 32
        visible = {}
        for y, _ in rows:
            offset = round((y - origin) / 117)
            level = selected + offset
            if level not in range(1, 7) or abs(y - origin - 117 * offset) > 4 or level in visible:
                return {}
            visible[level] = y
        if selected in visible:
            return visible
    if len(rows) != 5 or any(abs(b[0] - a[0] - 117) > 4 for a, b in pairwise(rows)):
        return {}
    start = 1 if rows[0][1] < 18 else 2
    return {i: int(y) for i, (y, _) in enumerate(rows, start)}


@dataclass(frozen=True)
class StageRow:
    y: int
    surprise: bool
    name_box: tuple[int, int, int, int]


def stage_rows(frame) -> list[StageRow]:
    """虚线贯穿每行，随列表一起滚动。只识别完整行，裁掉会干扰名字的虚线。"""
    dots = hud_crop(frame, 600, 158, 760, 947)[:, :, 1] < 175
    rows = []
    for band in _bands(dots.sum(axis=1) > 24):
        if len(band) > 5:
            continue
        y = 158 + round(band.mean())
        name = hud_crop(frame, 260, y - 14, 774, y + 14)
        ink = name[:, :, 1] < 182
        ink[11:17] = False
        xs = np.flatnonzero(ink.sum(axis=0) >= 3)
        if len(xs) < 5:
            continue
        ribbon = cv2.cvtColor(hud_crop(frame, 790, y - 15, 855, y + 15), cv2.COLOR_BGR2HSV)
        surprise = cv2.countNonZero(cv2.inRange(ribbon, (85, 52, 170), (179, 255, 255))) > 500
        rows.append(StageRow(y, surprise, (255 + int(xs[0]), y - 14, 266 + int(xs[-1]), y + 15)))
    if any(abs(b.y - a.y - 72) > 3 for a, b in pairwise(rows)):
        return []
    return rows


def stage_grade(frame, y: int) -> RaidGrade | None:
    """读取虚线左端的评级章。最高分的粉色章比普通章淡，未通关的圆点没有字母。"""
    badge = hud_crop(frame, 216, y - 17, 251, y + 18)
    hue, sat, value = cv2.split(cv2.cvtColor(badge, cv2.COLOR_BGR2HSV))
    color = sat > 52
    if np.count_nonzero(color & (hue >= 10) & (hue < 37)) > 540:
        return RaidGrade.SS
    if np.count_nonzero(color & (hue >= 124) & (hue < 151)) > 530:
        return RaidGrade.S
    if np.count_nonzero(color & (hue >= 96) & (hue < 124)) > 530:
        # A、B 共用蓝底。B 的左上有白色笔画，A 的斜边在这块区域右侧。
        stroke = np.count_nonzero(badge[4:10, 12:17, 1] > 186)
        if stroke >= 7:
            return RaidGrade.B
        if stroke <= 2:
            return RaidGrade.A
        return None
    if np.count_nonzero(color & (hue >= 44) & (hue < 96)) > 530:
        return RaidGrade.C
    if np.count_nonzero((sat > 25) & (hue >= 145)) > 240 and np.count_nonzero(value > 240) > 200:
        return RaidGrade.SSS
    center = value[10:25, 10:25]
    corners = value[np.ix_([0, 1, 33, 34], [0, 1, 33, 34])]
    if sat.mean() < 24 and 190 < center.mean() < 239 and center.std() < 6 and corners.mean() - center.mean() > 12:
        return RaidGrade.UNRATED
    return None


def stage_stars(frame) -> int | None:
    """右侧委托详情从上到下依次为通关和两档限时条件。金星已达成，灰星未达成。"""

    def has_star(mask):
        # 详情卡滑入时星心会偏移数个像素。找完整的星形，排除横向底纹及右侧文字。
        for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not (16 <= w <= 26 and 16 <= h <= 26 and 85 <= area <= 220):
                continue
            cx, cy = x + w // 2, y + h // 2
            if (
                abs(cx - 19) <= 8
                and abs(cy - 17) <= 5
                and cv2.countNonZero(mask[cy - 3 : cy + 3, cx - 3 : cx + 3]) >= 28
            ):
                return True
        return False

    stars = 0
    for index, (x, y) in enumerate(((1220, 293), (1215, 343), (1209, 392))):
        slot = hud_crop(frame, x - 19, y - 17, x + 19, y + 17)
        hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV)
        gold = has_star(cv2.inRange(hsv, (9, 145, 185), (33, 255, 255)))
        gray = has_star(cv2.inRange(hsv, (0, 0, 100), (179, 37, 199)))
        if gold == gray:
            return None
        if gold:
            if stars != index:
                return None
            stars += 1
    return stars


def key_matches(frame, surprise: bool, *, chest: bool) -> bool:
    """编队和开箱必须与预期的蓝色异辉晶钥石或金色晶钥石一致。"""
    bounds = (400, 390, 1070, 427) if chest else (490, 725, 524, 765)
    icon = cv2.cvtColor(hud_crop(frame, *bounds), cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(icon, (90, 50, 120), (125, 255, 255))
    gold_mask = cv2.inRange(icon, (12, 50, 120), (37, 255, 255))
    if chest:
        # 钥石右侧的消耗数字也是蓝色。2、3 和图标一样宽，按列间隙分离最右侧的数字。
        bands = list(_bands(blue_mask.any(axis=0)))
        if bands:
            blue_mask[:, bands[-1]] = 0

    blue, gold = cv2.countNonZero(blue_mask), cv2.countNonZero(gold_mask)
    expected, other = (blue, gold) if surprise else (gold, blue)
    return expected >= (40 if chest else 120) and expected > 2 * other


def tree_edge(frame, *, entrance=False) -> int:
    """宽树根左沿返回 -1，右沿返回 1。中间或画面不明时返回 0。"""
    if entrance:
        # 上坡处的右边可能是突起的石头，也可能已经悬空。仅在近处能看到蓝色深谷时向左收。
        valley = hud_crop(frame, 1250, 650, 1550, 920)
        blue = cv2.inRange(cv2.cvtColor(valley, cv2.COLOR_BGR2HSV), (91, 45, 145), (114, 255, 255))
        return int(cv2.countNonZero(blue) > blue.size * 0.28)

    def bark(*bounds):
        floor = cv2.cvtColor(hud_crop(frame, *bounds), cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(floor, (18, 58, 110), (71, 255, 255))
        return cv2.countNonZero(mask) / mask.size

    # 从起点折返时也可能走到侧枝旁的草丛。草叶密集，树皮则只有少数几条深色纹路。
    patch = cv2.resize(hud_crop(frame, 525, 770, 831, 945), (82, 47))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if np.mean(cv2.absdiff(gray[:, 2:], gray[:, :-2]) > 12) > 0.46:
        return -1
    # 左脚附近和更远处都要存在暗沟，避免把跟随角色的奇波或局部阴影当成左沿。
    left = bark(688, 698, 846, 829)
    if left < 0.58 and bark(495, 675, 687, 829) < 0.65 and bark(1130, 698, 1420, 829) > 0.20:
        return -1
    if left > 0.72 and bark(1340, 810, 1480, 965) < 0.60:
        return 1
    return 0


def investigation_markers(frame) -> list[tuple[int, int]]:
    """找白色三瓣轮廓内的蓝底。目标会叠在蓝天上，不能依赖外围颜色。"""
    hud = hud_crop(frame, 270, 115, 1650, 955)
    b, g, r = cv2.split(hud)
    white = ((r > 165) & (g > 182) & (b > 200)).view(np.uint8)
    # 标记有时紧挨光柱，先保留原始间隙；缩小后断开的白线再做闭运算。
    contours = cv2.connectedComponentsWithStats(white)[2][1:].tolist()
    if frame.shape[1] != 1920:
        joined = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours.extend(cv2.connectedComponentsWithStats(joined)[2][1:].tolist())
    hits = []
    for x, y, w, h, area in contours:
        if not (18 <= w <= 26 and 16 <= h <= 25 and 75 <= area <= 242):
            continue
        x, y = x + w // 2, y + h // 2
        if not (14 < x < hud.shape[1] - 14 and 14 < y < hud.shape[0] - 14):
            continue
        petals = (
            white[y - 10 : y, x - 4 : x + 5],
            white[y + 2 : y + 11, x - 11 : x - 2],
            white[y + 2 : y + 11, x + 2 : x + 11],
        )
        if not all(np.count_nonzero(tip) >= 10 for tip in petals):
            continue
        icon = hud[y - 11 : y + 12, x - 11 : x + 12]
        blue = cv2.inRange(cv2.cvtColor(icon, cv2.COLOR_BGR2HSV), (87, 49, 165), (121, 255, 255))
        if cv2.countNonZero(blue) >= 94 and not any(abs(px - x - 270) < 5 and abs(py - y - 119) < 5 for px, py in hits):
            hits.append((x + 270, y + 119))
    return hits


def chest_markers(frame) -> list[tuple[int, int]]:
    """黑色圆盘内的白色箱子。与调查标记共用距离读数。"""
    hud = hud_crop(frame, 270, 115, 1650, 955)
    gray = cv2.cvtColor(hud, cv2.COLOR_BGR2GRAY)
    white = cv2.inRange(hud, (168, 162, 157), (255, 255, 255))
    mask = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    hits = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if not (18 <= w <= 28 and 14 <= h <= 24 and area >= 206):
            continue
        x, y = x + w // 2, y + h // 2
        if not (22 < x < hud.shape[1] - 22 and 22 < y < hud.shape[0] - 22):
            continue
        if np.count_nonzero(gray[y - 17 : y + 17, x - 17 : x + 17] < 110) >= 520:
            hits.append((x + 270, y + 115))
    return hits
