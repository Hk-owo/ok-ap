"""按战斗帧采样顺序注册角色识别。"""

from .minamoto_chiyo_fire import update_minamoto_chiyo_fire_vision
from .ruby_ammo import update_ruby_ammo_vision
from .xiaoyu_fan import update_xiaoyu_fan_vision

VISION_UPDATERS = (update_xiaoyu_fan_vision, update_ruby_ammo_vision, update_minamoto_chiyo_fire_vision)
