"""实机队伍 HUD 的槽位几何与头像相似度。坐标以 1920×1080 客户区为基准。"""

from typing import TypeGuard

import cv2
import numpy as np

SLOT_COUNT = 3
PORTRAIT_SIZE = 56
PORTRAIT_TEXTURE_SIZE = 336
PLAYER_PORTRAIT_TEXTURE_SIZE = 664
_BUILTIN_SLOT_SCALE = 135
_BUILTIN_SLOT_X = 40
_BUILTIN_SLOT_Y = 33
_SLOT_STEP = 85
_Y, _X = np.ogrid[-17:18, -17:18]
_RADIUS = np.hypot(_Y, _X)
_BADGE_RIM = (_RADIUS >= 10) & (_RADIUS <= 12)
_BADGE_INSIDE = (_RADIUS >= 6) & (_RADIUS <= 9)
_BADGE_DIGIT = _RADIUS < 6
_DIAMOND = abs(_X) + abs(_Y)
_KO_EDGE = (_DIAMOND >= 11) & (_DIAMOND <= 13)
_KO_SLASH = (_DIAMOND < 10) & (abs(_X + _Y) <= 1)
_KO_INSIDE = (_DIAMOND < 10) & (abs(_X + _Y) >= 4)


def _slot_crop(frame: np.ndarray, index: int, left: int, top: int, size: int) -> np.ndarray:
    h, w = frame.shape[:2]
    top += index * _SLOT_STEP
    y1, y2 = round(top * h / 1080), round((top + size) * h / 1080)
    x1, x2 = round(left * w / 1920), round((left + size) * w / 1920)
    crop = frame[y1:y2, x1:x2, :3]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def valid_frame(frame: np.ndarray | None) -> TypeGuard[np.ndarray]:
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape[2] in (3, 4)
        and frame.dtype == np.uint8
        and min(frame.shape[:2]) >= 90
    )


def read_team_hud(frame: np.ndarray | None) -> tuple[float, ...]:
    """三个数字键徽标的字色对比度。空位为 0，出战角色的数字呈灰色。"""
    if not valid_frame(frame):
        return (0.0,) * SLOT_COUNT
    contrasts = []
    for index in range(SLOT_COUNT):
        badge = np.asarray(cv2.cvtColor(_slot_crop(frame, index, 1842, 216, 35), cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        background = badge[_BADGE_INSIDE].mean()
        rim = badge[_BADGE_RIM].mean() - background
        digit = float(np.percentile(badge[_BADGE_DIGIT], 95) - background)
        contrasts.append(digit if rim > 20 and digit > 25 else 0.0)
    return tuple(contrasts)


def read_slot_knockout(frame: np.ndarray | None, index: int) -> bool | None:
    """白色生命条确认存活。空条还需头像上的灰色斜杠菱形，遮挡时保留上次判定。"""
    if not valid_frame(frame) or not 0 <= index < SLOT_COUNT:
        return None
    bar = _slot_crop(frame, index, 1686, 260, 11)[4:6, :6].min(axis=2)
    if bar.mean() >= 200:
        return False
    if bar.max() >= 160:
        return None
    icon = _slot_crop(frame, index, 1775, 222, 35)
    edge = icon[_KO_EDGE]
    if not 75 <= edge.mean() <= 120 or edge.std() > 16:
        return None
    if min(edge.mean(), icon[_KO_SLASH].mean()) - icon[_KO_INSIDE].mean() >= 13:
        return True
    return None


def read_switch_hud(frame: np.ndarray) -> tuple[int | None, tuple[int, ...]]:
    """野外换人用的出战编号、有明确剩余生命的编号（从 1 开始）。不确定时不选。"""
    digits = read_team_hud(frame)
    # 骑乘或过渡期间数字可能全部变灰，不能直接取最暗的一个。
    dim = [i for i, value in enumerate(digits) if 0 < value < 115]
    if len(dim) != 1 or not any(value >= 115 for value in digits):
        return None, ()
    live = []
    for i, value in enumerate(digits):
        if not value:
            continue
        # 头像左侧白色生命条的起始段。下方的蓝条、头像和亮着的数字键都不能证明存活。
        strip = _slot_crop(frame, i, 1686, 260, 11).min(axis=2).mean(axis=1)
        fill = strip[4:6].mean()
        if fill >= 200 and fill - max(strip[:2].mean(), strip[-2:].mean()) >= 35:
            live.append(i + 1)
    return dim[0] + 1, tuple(live)


def slot_portrait(frame: np.ndarray, index: int) -> np.ndarray:
    return _slot_crop(frame, index, 1768, 215, PORTRAIT_SIZE)


def builtin_portrait_crop(texture: np.ndarray) -> np.ndarray | None:
    """按队伍槽位比例从高清透明头像直接裁出面部区域，供界面展示。"""
    if texture.shape not in ((PORTRAIT_TEXTURE_SIZE,) * 2 + (4,), (PLAYER_PORTRAIT_TEXTURE_SIZE,) * 2 + (4,)):
        return None
    h, w = texture.shape[:2]
    x1 = round(w * _BUILTIN_SLOT_X / _BUILTIN_SLOT_SCALE)
    y1 = round(h * _BUILTIN_SLOT_Y / _BUILTIN_SLOT_SCALE)
    x2 = round(w * (_BUILTIN_SLOT_X + PORTRAIT_SIZE) / _BUILTIN_SLOT_SCALE)
    y2 = round(h * (_BUILTIN_SLOT_Y + PORTRAIT_SIZE) / _BUILTIN_SLOT_SCALE)
    return texture[y1:y2, x1:x2].copy()


def builtin_portrait(texture: np.ndarray) -> np.ndarray | None:
    """保留资源原图，仅在载入时把透明头像投影到队伍槽位。"""
    if texture.shape not in ((PORTRAIT_TEXTURE_SIZE,) * 2 + (4,), (PLAYER_PORTRAIT_TEXTURE_SIZE,) * 2 + (4,)):
        return None
    # HeroM 和主角的战斗照片使用同一槽位，1080p 下全图约为 135 像素。
    scaled = cv2.resize(texture, (_BUILTIN_SLOT_SCALE, _BUILTIN_SLOT_SCALE), interpolation=cv2.INTER_AREA)
    return scaled[
        _BUILTIN_SLOT_Y : _BUILTIN_SLOT_Y + PORTRAIT_SIZE,
        _BUILTIN_SLOT_X : _BUILTIN_SLOT_X + PORTRAIT_SIZE,
    ].copy()


def portrait_score(portrait: np.ndarray, template: np.ndarray) -> float:
    # 搜索头像中央，给不同分辨率的像素取整和 HUD 动画留少量余量。
    # 轻度平滑可以抑制不同分辨率、背景特效和抗锯齿造成的高频差异。
    crop = cv2.GaussianBlur(template, (0, 0), 1.1)[7:-7, 7:-7]
    center = crop[:, :, :3]
    mask = None
    if crop.shape[2] == 4:
        # 透明边缘透出实时场景。只比较平滑后仍不透明的区域，用户截图继续整块比较。
        opaque = crop[:, :, 3] > 245
        if not opaque.any():
            return 0.0
        if not opaque.all():
            mask = opaque.astype(np.uint8)
    if cv2.meanStdDev(center, mask=mask)[1].max() < 3:
        return 0.0  # 常色模板的归一化相关系数没有意义。
    scores = cv2.matchTemplate(
        cv2.GaussianBlur(portrait[:, :, :3], (0, 0), 1.1), center, cv2.TM_CCOEFF_NORMED, mask=mask
    )
    # 掩码内没有方差时，OpenCV 可能给出 NaN 或无穷大。
    return float(scores.max(initial=0, where=np.isfinite(scores)))
