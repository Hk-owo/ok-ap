"""野外闪光标记与锁定星标。识别坐标以 960×540 为基准。"""

import cv2
import numpy as np


def hunt_view(frame):
    return cv2.resize(frame[:, :, :3], (960, 540), interpolation=cv2.INTER_AREA)


def _in_range(image: np.ndarray, lower: tuple[int, int, int], upper: tuple[int, int, int]) -> np.ndarray:
    return cv2.inRange(image, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))


_LOCK_Y, _LOCK_X = np.ogrid[-11:12, -11:12]
_LOCK_RADIUS2 = _LOCK_X**2 + _LOCK_Y**2
_LOCK_HALO = (_LOCK_RADIUS2 >= 9) & (_LOCK_RADIUS2 <= 49)
_LOCK_OUTSIDE = _LOCK_RADIUS2 >= 100


def _has_star_rays(green):
    # 锁定星标的四条白色尖角比两侧红晕亮。允许一角被特效遮住，
    # 同时排除小玉花瓣、衣饰上的圆形高光。中心取三列以容忍取整偏移。
    rays = 0
    for turns in range(4):
        tip = np.rot90(green, turns)[6:9]
        center = tip[:, 10:13].max(axis=1)
        sides = np.maximum(tip[:, 8:10].mean(axis=1), tip[:, 13:15].mean(axis=1))
        if np.mean(center - sides) > 20:
            rays += 1
    return rays >= 3


def has_kibo_target_lock(frame):
    """The white lock-on star has a red glow even on a neutral Kibo with no health bar."""
    if frame is None:
        return False
    view = hunt_view(frame)
    field = view[:465, 108:850]
    white = _in_range(field, (189, 205, 245), (255, 255, 255))
    # Flying targets can reach the top edge. Exclude the flanking HUD icons there.
    white[:48, :215-108] = 0
    white[:48, 605-108:] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(white)
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:], strict=True):
        if not (3 <= w <= 10 and 3 <= h <= 10 and 7 <= area <= 42):
            continue
        x, y = round(cx) + 108, round(cy)
        patch = view[max(y-11, 0):y+12, x-11:x+12]
        if y < 11:
            patch = cv2.copyMakeBorder(patch, 11-y, 0, 0, 0, cv2.BORDER_REPLICATE)
        b, g, r = patch.astype(np.int16).transpose(2, 0, 1)
        # A blue-purple body can tint the halo while its red light still peaks at the star.
        red = r - np.maximum((b + g) // 2, g)
        halo = red[_LOCK_HALO]
        if np.mean(halo > 22) < 0.70 or np.median((g - b)[_LOCK_HALO]) > 26:
            continue
        if np.median(halo) - np.median(red[_LOCK_OUTSIDE]) > 24 and _has_star_rays(g):
            return True
    return False


def _compact_badge_body(hsv, x, y, scale):
    """Both ears and the body form a bounded blue-purple silhouette above the base."""
    # Quest markers and companion wings can mimic both ears against grass.
    # A real badge has a solid violet centre even under the discovery halo.
    cx, cy = x - round(4 * scale), y + round(2 * scale)
    r = max(1, round(3 * scale))
    centre = hsv[cy-r:cy+r+1, cx-r:cx+r+1]
    violet = _in_range(centre, (110, 16, 145), (155, 255, 255))
    if np.count_nonzero(violet) < 0.60 * violet.size:
        return False
    radius = round(22 * scale)
    left, top = max(0, x-radius), max(0, y-radius)
    crop = hsv[top:y+radius+1, left:x+radius+1]
    cool = _in_range(crop, (94, 16, 145), (169, 255, 255))
    for bx, by, width, height, area in cv2.connectedComponentsWithStats(cool)[2][1:]:
        dx, dy = bx + left - x, by + top - y
        if (-18*scale <= dx <= -5*scale and -12*scale <= dy <= -scale
                and -scale <= dx+width <= 9*scale and 5*scale <= dy+height <= 17*scale
                and area >= 0.42 * width * height):
            return True
    return False


def special_kibo_markers(view):
    """检测野外和小地图上共用的稀有标记：蓝紫双耳、蓝色身体、金色底座和右上星芒。"""
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    purple = _in_range(hsv, (128, 18, 150), (167, 163, 255))
    blue = _in_range(hsv, (99, 17, 166), (128, 174, 255))
    gold = _in_range(hsv, (11, 24, 145), (46, 177, 255))
    pale = _in_range(hsv, (0, 0, 193), (179, 57, 255))
    for x0, y0, x1, y1, scales in ((21, 11, 119, 111, (0.55, 0.70)),
                                    (14, 12, 947, 519, (0.85, 1.0, 1.18))):
        components = cv2.connectedComponentsWithStats(purple[y0:y1, x0:x1])
        for (_, _, w, h, area), (cx, cy) in zip(components[2][1:], components[3][1:], strict=True):
            if not (2 <= w <= 13 and 2 <= h <= 16 and 4 <= area <= 100):
                continue
            for scale in scales:
                # 以右耳为锚点按同一缩放采样，容许游戏发光动画和不同背景透过图标。
                x, y = x0 + cx, y0 + cy
                r = max(1, round(2 * scale))

                def ink(mask, dx, dy, x=x, y=y, scale=scale, r=r):
                    px, py = round(x + dx * scale), round(y + dy * scale)
                    return mask[py-r:py+r+1, px-r:px+r+1].mean() / 255

                # The left ear rises above the purple one. Lit grass can mimic the
                # body, glint and amber base without a blue tip in this position.
                if (ink(blue, -5, -1) > 0.40 and ink(blue, -8, -5) > 0.24
                        and ink(blue, -4, 6) > 0.36
                        and ink(gold, -4, 12) > 0.38
                        and ink(pale, -4, 3) > 0.22
                        and ink(gold, 4, -4) > 0.10
                        and _compact_badge_body(hsv, round(x), round(y), scale)):
                    yield round(x), round(y)
                    break


def _badge_ring(view, x, y):
    ring = cv2.cvtColor(view[y-27:y+28, x-27:x+28], cv2.COLOR_BGR2HSV)
    gold = _in_range(ring, (8, 12, 142), (46, 204, 255))
    angles = np.arange(24) * (2 * np.pi / 24)
    radii = np.arange(14, 27)[:, None]
    rows = np.rint(27 + radii * np.sin(angles)).astype(int)
    cols = np.rint(27 + radii * np.cos(angles)).astype(int)
    return gold[rows, cols] != 0


def shiny_badge_rim(view, x, y):
    """Check the lower-left glint and the cool seam above the badge's amber base."""
    scale = 0.65 if x < 119 and y < 111 else 1.0
    glint = view[y+round(7*scale):y+round(15*scale), max(0, x-round(17*scale)):x-round(9*scale)]
    if not glint.size:
        return False
    gold = _in_range(cv2.cvtColor(glint, cv2.COLOR_BGR2HSV), (8, 18, 145), (46, 188, 255))
    if np.count_nonzero(gold) < 0.15 * gold.size:
        return False
    body = view[y-round(6*scale):y+round(9*scale), x-round(14*scale):x+1]
    blue = _in_range(cv2.cvtColor(body, cv2.COLOR_BGR2HSV), (97, 22, 175), (149, 195, 255))
    if np.count_nonzero(blue) < 0.20 * blue.size:
        return False
    patch = view[y:y+21, x-11:x+2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    cool = (hue >= 69) & (hue <= 118) & (sat >= 12) & (val >= 205)
    amber = (hue >= 8) & (hue <= 38) & (sat >= 40) & (val >= 165)
    cool_rows = cool.sum(axis=1)
    amber_rows = amber.sum(axis=1)
    has_seam = False
    for row in range(5, len(patch)-3):
        if amber_rows[row] >= 4 and max(cool_rows[row-4:row]) >= 4:
            has_seam = True
            if min(amber_rows[row+2:min(row+7, len(patch))]) <= 2:
                return True
    # The discovery halo can merge with the base. From the right ear, shift
    # to the badge centre and check that the gold ends outside a common radius.
    cx, cy = x - 3, y + 2
    if has_seam and 27 <= cx < view.shape[1] - 27 and 27 <= cy < view.shape[0] - 27:
        ring = _badge_ring(view, cx, cy)
        return bool(np.any((ring[:-6] & ~ring[6:]).sum(axis=1) >= 18))
    return False
