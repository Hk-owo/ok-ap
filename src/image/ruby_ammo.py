"""红宝石身侧的弹药 HUD 随角色投影移动。"""

import cv2

from src.image.combat_hud import hud_crop
from src.image.team_portraits import valid_frame


def ruby_ammo_empty(frame) -> bool | None:
    """判断弹药是否归零。HUD 被遮挡或读数不清时返回 None。"""
    if not valid_frame(frame):
        return None
    region = hud_crop(frame, 1010, 545, 1350, 890)
    white = cv2.inRange(cv2.cvtColor(region, cv2.COLOR_BGR2HSV), (0, 0, 211), (180, 44, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    readings = []
    for x, y, w, h, area in stats[1:]:
        # 数字右下方的白色齿轮、右侧星标和上方圆弧一起定位读数。
        if not (21 <= w <= 28 and 18 <= h <= 25 and 160 <= area <= 270):
            continue
        if x < 54 or y < 32 or x + 50 >= white.shape[1]:
            continue
        star = white[y - 5:y + 9, x + 31:x + 50]
        arc = white[y - 28:y - 13, x + 5:x + 30]
        if cv2.countNonZero(star) < 17 or cv2.countNonZero(arc) < 13:
            continue

        digits = [
            (index, dx, dy, dw, dh)
            for index, (dx, dy, dw, dh, pixels) in enumerate(stats[1:], 1)
            if x - 53 <= dx and dx + dw <= x + 3 and y - 1 <= dy + dh <= y + 9
            and 5 <= dw <= 26 and 25 <= dh <= 33 and pixels >= (45 if dw <= 12 else 70)
        ]
        if len(digits) == 2:
            (_, left_x, left_y, left_w, _), (_, right_x, right_y, _, _) = sorted(
                digits, key=lambda digit: digit[1],
            )
            # 10 至 12 的十位和个位共用基线。个位的 0 不代表空弹匣。
            if (left_w <= 15 and abs(left_y - right_y) <= 4
                    and 0 <= right_x - left_x - left_w <= 8
                    and x - 25 <= right_x <= x - 2):
                readings.append(False)
            continue
        if len(digits) != 1:
            continue
        index, dx, dy, dw, dh = digits[0]
        if not x - 29 <= dx <= x - 12:
            continue
        glyph = (labels[dy:dy + dh, dx:dx + dw] == index).astype("uint8")
        contours, hierarchy = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [cv2.boundingRect(contour) for contour, node in zip(contours, hierarchy[0]) if node[3] >= 0]
        # 0 的唯一内孔贯穿字形中段，6、8、9 的孔更短或偏向一端。
        readings.append(len(holes) == 1 and holes[0][3] >= dh * .63
                        and holes[0][1] <= dh * .23
                        and holes[0][1] + holes[0][3] >= dh * .77)
    return bool(readings[0]) if len(readings) == 1 else None
