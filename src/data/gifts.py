"""赠礼名单、选礼和同种礼物的批量赠送规则。"""

from dataclasses import dataclass

from src.data.char_templates import load_builtin_char_portrait_index


@dataclass(frozen=True)
class Recipient:
    character: str
    limit: int = 10
    ignore_preference: bool = False


def recipients(value) -> list[Recipient]:
    """按保存顺序读取。无效配置不能放宽喜好限制或重复计算同一角色的上限。"""
    available = set(load_builtin_char_portrait_index()) - {"Starborn"}
    result = []
    for row in value if isinstance(value, list) else ():
        if not isinstance(row, dict):
            continue
        name = row.get("character")
        limit = row.get("limit", 10)
        if not isinstance(name, str) or name not in available or type(limit) is not int or not 1 <= limit <= 10:
            continue
        result.append(Recipient(name, limit, row.get("ignore_preference") is True))
        available.remove(name)
    return result


@dataclass(frozen=True)
class Gift:
    x: int
    points: int
    stock: int
    liked: bool

    def eligible(self, recipient: Recipient) -> bool:
        return self.stock > 0 and (self.liked or recipient.ignore_preference)


def choose_gift(gifts: tuple[Gift, ...], recipient: Recipient, level: int, remaining: int) -> Gift | None:
    if level >= 10 or remaining <= 0:
        return None
    eligible = [g for g in gifts if g.eligible(recipient)]
    if level == 9:
        finishing = [g for g in eligible if g.points >= remaining]
        if finishing:
            return min(finishing, key=lambda g: g.points)
    return max(eligible, key=lambda g: g.points, default=None)


def gift_quantity(gift: Gift, limit: int, daily: int, level: int, remaining: int, options: set[int]) -> int:
    """按本轮剩余上限、今日次数和当前库存合批。options 是各屏可用礼物的单份加成。"""
    quantity = min(limit, daily, gift.stock)
    if level >= 10 or remaining <= 0:
        return 0
    if level < 8:
        return quantity
    # 升到 9 级后重新比较所有礼物。9 级时只送到满级，并保留更便宜的最后一份。
    needed = (remaining + gift.points - 1) // gift.points
    if level == 9 and 1 < needed <= quantity:
        last = remaining - (needed - 1) * gift.points
        if any(last <= points < gift.points for points in options):
            return needed - 1
    return min(quantity, needed)
