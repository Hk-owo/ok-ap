"""内置队伍轴注册表。"""

from .minamoto_chiyo_team import MinamotoChiyoTeamAxis
from .morwyn_team import MorwynTeamAxis
from .peipei_team import PeipeiTeamAxis
from .ruby_team import RubyTeamAxis
from .shalle_team import ShalleTeamAxis
from .tushan_team import TushanXiaoyuTeamAxis

TEAM_AXIS_CLASSES = (
    MinamotoChiyoTeamAxis,
    TushanXiaoyuTeamAxis,
    MorwynTeamAxis,
    PeipeiTeamAxis,
    RubyTeamAxis,
    ShalleTeamAxis,
)
