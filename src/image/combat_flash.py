"""识别敌人招式的红黄十字，坐标统一到 960×540。"""

import cv2
import numpy as np

from src.image.team_portraits import valid_frame

_H_CLOSE = np.ones((1, 9), np.uint8)
_V_CLOSE = _H_CLOSE.T.copy()
_H_LONG = np.ones((1, 67), np.uint8)
_V_LONG = np.ones((65, 1), np.uint8)
_JOIN = np.ones((5, 5), np.uint8)


def _has_cross(mask, brightness):
    horizontal = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _H_CLOSE), cv2.MORPH_OPEN, _H_LONG)
    vertical = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _V_CLOSE), cv2.MORPH_OPEN, _V_LONG)
    intersections = cv2.dilate(horizontal, _JOIN) & cv2.dilate(vertical, _JOIN)
    _, _, _, centers = cv2.connectedComponentsWithStats(intersections)
    for cx, cy in centers[1:]:
        x, y = round(cx), round(cy)
        if not (64 <= x < mask.shape[1] - 64 and 64 <= y < mask.shape[0] - 64):
            continue
        if brightness[y - 8:y + 9, x - 8:x + 9].max() < 240:
            continue
        row = mask[y - 2:y + 3, x - 64:x + 64].max(axis=0)
        column = mask[y - 64:y + 64, x - 2:x + 3].max(axis=1)
        # Require four thin, extended arms. A bright core or expanding ring alone is insufficient.
        if min(row[:40].sum(), row[-40:].sum(), column[:40].sum(), column[-40:].sum()) >= 28:
            return True
    return False


def read_combat_flash(frame):
    if not valid_frame(frame):
        return None
    view = cv2.resize(frame[:, :, :3], (960, 540), interpolation=cv2.INTER_AREA)[65:485, 112:851]
    hue, saturation, brightness = cv2.split(cv2.cvtColor(view, cv2.COLOR_BGR2HSV))
    red = ((hue <= 12) | (hue >= 166)) & (saturation >= 58) & (brightness >= 150)
    yellow = (hue >= 12) & (hue <= 39) & (saturation >= 30) & (brightness >= 151)
    for color, mask in (("red", red), ("yellow", yellow)):
        if _has_cross(mask.astype(np.uint8), brightness):
            return color
    return None
