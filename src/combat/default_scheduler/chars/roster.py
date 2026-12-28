"""通用职业角色映射（纯继承职业基类的角色）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .abby import AbbyBehavior
from .base import BaseBehavior
from .cathbelle import CathbelleBehavior
from .faridah import FaridahBehavior
from .luruka import LurukaBehavior
from .maple import MapleBehavior
from .metsa import MetsaBehavior
from .minamoto_chiyo import MinamotoChiyoBehavior
from .mitty import MittyBehavior
from .morwyn import MorwynBehavior
from .peipei import PeipeiBehavior
from .roles import RoleAmplify, RoleAssault, RoleBreak, RoleBurst, RoleEndow
from .ruby import RubyBehavior
from .shalle import ShalleBehavior
from .starborn import StarbornBehavior
from .tushan_xiaoyu import TushanXiaoyuBehavior

if TYPE_CHECKING:
    from src.combat.combat import Combat


ROSTER_ROLE_MAP: dict[str, type[BaseBehavior]] = {
    "Anais": RoleEndow,
    "HanYouyou": RoleAmplify,
    "Katalua": RoleEndow,
    "LanXiangzi": RoleAmplify,
    "Lily": RoleAmplify,
    "MinamotoChiyo": RoleBurst,
    "Morwyn": RoleAssault,
    "Nono": RoleBreak,
    "Peipei": RoleBurst,
    "Pengpeng": RoleAmplify,
    "Ruby": RoleAssault,
    "Shalle": RoleBurst,
    "Symphoria": RoleAssault,
    "Terara": RoleAssault,
    "TushanXiaoyu": RoleAssault,
}

BEHAVIOR_REGISTRY: dict[str, type[BaseBehavior]] = {
    **ROSTER_ROLE_MAP,
    "Abby": AbbyBehavior,
    "Cathbelle": CathbelleBehavior,
    "Faridah": FaridahBehavior,
    "Luruka": LurukaBehavior,
    "Maple": MapleBehavior,
    "Metsa": MetsaBehavior,
    "MinamotoChiyo": MinamotoChiyoBehavior,
    "Mitty": MittyBehavior,
    "Starborn": StarbornBehavior,
    "Morwyn": MorwynBehavior,
    "Peipei": PeipeiBehavior,
    "Ruby": RubyBehavior,
    "Shalle": ShalleBehavior,
    "TushanXiaoyu": TushanXiaoyuBehavior,
}


def resolve_behaviors(combat: Combat) -> dict[int, BaseBehavior]:
    return {char.index: BEHAVIOR_REGISTRY.get(char.char_name, BaseBehavior)(char) for char in combat.chars}
