"""危机讨伐没有小地图。用调查标记的投影和米数引导移动，战斗切换后重新定向。"""

import re
from contextlib import ExitStack
from dataclasses import dataclass

from src.image.crisis_raid import chest_markers, investigation_markers, tree_edge
from src.interaction.key import hold_key


@dataclass(frozen=True)
class Marker:
    x: int
    y: int
    distance: int


def read_marker(task, frame, *, chest=False) -> Marker | None:
    points = chest_markers(frame) if chest else investigation_markers(frame)
    if not points:
        return None
    boxes = []
    for x, y in points:
        # 标记转到左侧时，距离可能和固定的 Tab 提示相邻，宽框会把 57m 读成 ab57m。
        half = 25 if x < 390 and 400 <= y <= 455 else 31
        boxes.append(task.box_of_screen((x - half) / 1920, (y + 13) / 1080, (x + half) / 1920, (y + 43) / 1080))
    hits = task.ocr_batch(boxes, frame=frame, threshold=0.76)
    for (x, y), text in zip(points, hits, strict=True):
        if text and (match := re.fullmatch(r"(\d{1,3})\s*[mM]", text.name.strip())):
            distance = int(match[1])
            if 0 < distance <= (55 if chest else 160):
                return Marker(x, y, distance)
    return None


# 每个路段按到下一调查点的距离从远到近排列。每项依次为距离下界（米，不含）、
# 移动键、标记相对画面中心的横向偏移（1920 逻辑像素，正值表示看向目标左边）。
# 短途、没有列出的路段以及最后一段都直行。
_APPROACHES = {
    # 岩壁右侧绕上宽树根，随后在树干向左弯曲处逐渐回正。
    (620, 3): (
        (86, "w", 0),
        (74, "wd", -110),
        (71, "w", -490),
        (61, "wd", 70),
        (55, "wd", 294),
        (44, "w", -145),
        (32, "w", -90),
    ),
    # 远处先对准遗迹楼梯中段，过左侧矮墙后才向左上台阶。下一段沿横廊走到转角再转向首领。
    (630, 3): ((29, "w", 245), (20, "w", 455)),
    (630, 4): ((44, "wd", 80), (30, "w", -255)),
    # 右侧楼梯上高台，转向石堆，跳上横跨中庭的树干。
    (637, 2): ((46, "wd", -305), (40, "d", 406), (34, "w", -265), (19, "w", 290)),
    # 右侧石板断开，从左边斜坡上桥，再略向右避开桥面末段的左侧缺口。
    (637, 3): ((45, "w", 275), (35, "w", 142), (20, "w", -115)),
    # 先穿过房间左侧的缺口，再右转进横廊。
    (6902, 2): ((36, "wa", -235), (24, "wa", -125), (17, "w", 255)),
}

# 侧墙附近受阻的距离范围、退回入口时的距离和横向偏移。
_ENTRANCES = {(630, 3): (19, 31, 36, 0), (6902, 2): (34, 40, 42, 285)}


def approach(map_id, checkpoint, distance):
    for limit, keys, bias in _APPROACHES.get((map_id, checkpoint), ()):
        if distance > limit:
            return keys, bias
    return "w", 0


class RaidNavigator:
    def __init__(self, task, map_id, checkpoint, *, chest=False):
        self.task = task
        self.map_id = map_id
        self.checkpoint = checkpoint
        self.chest = chest
        self.next_input = 0.0
        self.before = None
        self.before_retreat = None
        self.last_distance = None
        self.unconfirmed_distance = None
        self.blocked = 0
        self.best = None
        self.returning = False
        self.back_to_stairs = False
        self.at_entrance = map_id != 637 or checkpoint != 2 or chest
        self.progress_time = task.active_time()

    def _jump(self, keys):
        """二段跳是一个完整手势。异常、取消或方向键拒绝时释放已经按下的键。"""
        task = self.task
        with ExitStack() as stack:
            for key in keys:
                if stack.enter_context(hold_key(task, key)) is None:
                    return
            task.send_key("space", down_time=0.08, after_sleep=0.24)
            task.send_key("space", down_time=0.08, after_sleep=0.72)

    def step(self, frame) -> bool:
        """返回本轮是否还在跟随标记。波次关卡的开战点消失后交还给战斗识别。"""
        task = self.task
        now = task.active_time()
        if now < self.next_input:
            return True
        if now - self.progress_time > 45:
            raise TimeoutError(task.tr("调查点距离长时间没有缩短，已停止移动。"))
        marker = read_marker(task, frame, chest=self.chest)
        if marker is None:
            self.unconfirmed_distance = None
            return False
        # 飞行奇波遮挡时，15m 偶尔会被读成 115m。单步不可能走这么远，
        # 先在新帧确认大幅跳变，仍允许坠落后确实回到副本入口。
        distance = marker.distance
        if (
            self.last_distance is not None
            and abs(distance - self.last_distance) > 15
            and (self.unconfirmed_distance is None or abs(distance - self.unconfirmed_distance) > 2)
        ):
            self.unconfirmed_distance = distance
            self.next_input = task.active_time() + 0.12
            return True
        self.unconfirmed_distance = None
        self.last_distance = distance
        self.drive(marker, frame)
        return True

    def _direction(self, distance, y):
        if self.chest:
            return "w", 0
        if self.map_id == 637 and self.checkpoint == 2:
            if 17 <= distance <= 32 and y < 380 and self.blocked >= 2:
                # 从台阶或树桥末端滑到墙下后，标记从脚下移到头顶。原路退回入口。
                self.at_entrance = False
            if self.at_entrance and 40 < distance <= 43 and self.blocked:
                return "w", -265
        if not self.at_entrance:
            # 第一战经常在楼梯的侧面结束。先退回火盆所在的入口，避免在台阶旁贴墙。
            if distance < 52:
                return "s", 290 if distance < 40 else 0
            self.at_entrance = True
            self.before = self.best = None
            self.blocked = 0
        # 进入楼梯或侧门时贴墙，沿左后方退到入口，再按新投影调整方向。
        if entry := _ENTRANCES.get((self.map_id, self.checkpoint)):
            near, far, entrance, bias = entry
            # 从楼梯左侧贴近矮墙时，台阶就在右前方。先跳上去，仍受阻再退回入口。
            if self.map_id == 630 and 24 <= distance <= 29 and y >= 390 and self.blocked == 2:
                return "wd", 455
            if near <= distance <= far and self.blocked >= 2:
                self.back_to_stairs = True
            if self.back_to_stairs:
                self.blocked = 0
                if distance < entrance:
                    return "sa", bias
                self.back_to_stairs = False
                self.before_retreat = None
        if self.map_id == 620 and self.checkpoint == 3:
            # 踩空会回到副本起点，调查目标仍是首领。沿最初的山道绕过断崖。
            if distance > 122 and (self.best is None or self.best < 105):
                self.returning = True
                self.best = None
                self.blocked = 0
                self.before = None
            if self.returning:
                if distance > 120:
                    return "w", 180
                if distance > 112:
                    return "w", -325
                if distance > 98:
                    return "wd", 35
                if distance > 86:
                    return "w", -480
                self.returning = False
        return approach(self.map_id, self.checkpoint, distance)

    def drive(self, marker: Marker, frame=None):
        task = self.task
        x, y, distance = marker.x, marker.y, marker.distance
        if self.before is not None:
            self.blocked = 0 if distance < self.before else self.blocked + 1
            self.before = None
        keys, bias = self._direction(distance, y)
        if self.best is None or distance < self.best:
            self.best = distance
            self.progress_time = task.active_time()

        # 目标在背后时，图标沿椭圆边缘滑动。这时必须先转向，横坐标居中也不能前进。
        edge = ((x - 960) / 624) ** 2 + ((y - 536) / 350) ** 2
        error = x - 960 - bias
        if edge > 0.95 and (abs(x - 960) > 520 or y > 735):
            dx = 570 if x >= 960 else -570
        elif abs(error) > (58 if distance > 12 else 88):
            dx = max(-530, min(530, round(error * 0.67)))
        else:
            dx = 0
        dy = max(-142, min(142, round((y - 440) * 0.46))) if y < 250 or y > 710 else 0
        if dx or dy:
            task.active_and_send_mouse_delta(dx, dy, steps=5, delay=0.018)
            self.next_input = task.active_time() + 0.23
            return
        if distance <= 2 and self.chest:
            return
        if not self.at_entrance:
            # 退路被阶梯的侧壁挡住时，先向左离开墙角，下一帧重新对准调查点。
            stuck = 17 <= distance <= 44 and self.before_retreat == distance
            self.before_retreat = None if stuck else distance
            task.move_keys("a" if stuck else "s", 2.7 if stuck else 1.35)
            self.next_input = task.active_time() + 0.12
            return
        if self.back_to_stairs:
            # 左后退到柱脚时可能卡在两面墙之间。只在确认没有退远后换右后方脱离。
            stuck = self.before_retreat is not None and distance <= self.before_retreat
            self.before_retreat = None if stuck else distance
            task.move_keys("sd" if stuck else keys, 1.35)
            self.next_input = task.active_time() + 0.12
            return
        self.before = distance
        at_tree = not self.chest and self.map_id == 620 and self.checkpoint == 3
        side = tree_edge(frame, entrance=distance > 71) if at_tree and 55 < distance <= 74 and frame is not None else 0
        if side > 0:
            # 入口处镜头朝右，在右沿要向左前方走。进入弯道后只需停止向右横移。
            task.move_keys("wa" if distance > 71 else "w", 0.85)
        elif side < 0 and 61 < distance <= 69:
            # 同一米数既可能在主干，也可能在左边的侧枝上。先横移到主干再沿坡前进。
            task.move_keys("d", 0.85)
        elif self.blocked >= 1 and at_tree and 69 <= distance <= 73:
            # 在石堆处向右靠近宽树根，直到对准上坡。直跳会落到左侧的窄枝下。
            task.move_keys("d", 0.8)
        elif self.blocked >= 3 and at_tree and 54 <= distance <= 66:
            # 树根分叉处若被左边的拱顶卡住，向右移上主干后立刻重新定向。
            self._jump("d")
            self.blocked = 0
            self.before = None
        elif (
            not self.chest
            and self.map_id == 637
            and self.checkpoint == 4
            and 52 <= distance <= 58
            and self.blocked == 1
        ):
            # 通道右侧有一根凸出的门柱。左移后重新观测，避开柱脚。
            task.move_keys("a", 0.9)
        elif (
            self.map_id == 620
            and self.checkpoint == 2
            and not self.chest
            and 35 <= distance <= 40
            and self.blocked >= 2
        ):
            # 贴在树根下方时原地跳会撞到树干。左前跳仍不动就向左后方退到山道。
            if self.blocked == 2:
                self._jump("wa")
            else:
                task.move_keys("sa", 1.35)
                self.before = None
                self.blocked = 0
        elif self.blocked in (2, 3) and not self.chest:
            self._jump(keys)
        elif self.blocked >= 4:
            # 正面持续受阻，横移后按新投影再定向。
            task.move_keys("d" if self.blocked < 7 else "a", 0.65)
            if self.blocked >= 9:
                self.blocked = 0
        else:
            seconds = min(1.35, max(0.24, (distance - 2) / 5))
            task.move_keys(keys, seconds)
        self.next_input = task.active_time() + 0.12
