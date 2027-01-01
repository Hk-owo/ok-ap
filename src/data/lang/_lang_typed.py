"""由 tools/gen_lang_stubs.py 自动生成，请勿手改。

为 self.lang.<模块>.<key> 提供静态类型提示：
  - 自动补全：输入 self.lang.<模块>. 时列出全部 key
  - 悬浮提示：hover 显示该 key 在基准语言下的对应值

string 节点 -> str（运行时按当前 UI 语言取值，docstring 显示基准值）；
pattern 节点 -> re.Pattern[str]（docstring 显示文本）。
"""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import LangModule as _LangModuleBase

    _LangModuleBaseT = _LangModuleBase
else:
    _LangModuleBaseT = object


class AbyssModule(_LangModuleBaseT):
    """abyss — OCR 语言节点（值取自 zh_CN）"""

    buff_title: str
    """遗响"""

    room_cleared: str
    """QUESTCLEARED"""

    continue_room: str
    """继续"""

    results: str
    """BATTLERESULTS"""

    failed: str
    """DUELDEFEAT"""

    exit_challenge: str
    """退出挑战"""

    save_exit: str
    """保存并退出"""

    resume_challenge: str
    """继续挑战"""

    abandon: str
    """放弃挑战"""

    leave_without_saving: str
    """取消"""


class AbyssSurveyModule(_LangModuleBaseT):
    """abyss_survey — OCR 语言节点（值取自 zh_CN）"""

    buff: str
    """极锐"""

    challenge: str
    """开始挑战"""

    close: str
    """关闭"""

    commission: str
    """委托"""

    echo: str
    """恒溯"""

    gather: str
    """星协集会"""

    go: str
    """前往"""

    mode: str
    """塑流"""

    pause: str
    """时序暂停"""

    retry: str
    """重新挑战本间"""

    squad: str
    """预设编队"""

    tide: str
    """汐变"""

    tier: str
    """影IV"""

    title: str
    """日渡尘影"""

    wave: str
    """波次"""


class ChiyoModule(_LangModuleBaseT):
    """chiyo — OCR 语言节点（值取自 zh_CN）"""

    event: re.Pattern[str]
    """刃鸣|狩猎盛典"""

    quest_prompt: re.Pattern[str]
    """解锁活动|完成任务|立即前往"""

    opening: re.Pattern[str]
    """开幕.{0,3}狩猎|狩猎盛典"""

    activity_menu: re.Pattern[str]
    """活动"""

    skip_scene: re.Pattern[str]
    """跳过|略过"""

    leave_map: re.Pattern[str]
    """行动力|游历"""

    formation_button: re.Pattern[str]
    """^\\s*编\\s*队\\s*$"""

    shop_unavailable: re.Pattern[str]
    """售罄|已达到每日购买上限"""

    claim: re.Pattern[str]
    """^\\s*领[取収]\\s*$"""

    milestone_complete: re.Pattern[str]
    """已完成|已领取"""

    claimed: re.Pattern[str]
    """已领取"""


class CloudRouteModule(_LangModuleBaseT):
    """cloud_route — OCR 语言节点（值取自 zh_CN）"""

    takeoff: re.Pattern[str]
    """起飞"""

    altitude: re.Pattern[str]
    """提升高度|降低高度"""


class CommissionModule(_LangModuleBaseT):
    """commission — OCR 语言节点（值取自 zh_CN）"""

    investigate_objective: re.Pattern[str]
    """前往调查"""

    reward_objective: re.Pattern[str]
    """宝箱|领取任务奖励"""

    event_menu: str
    """活动"""

    event_view: str
    """前往查看"""

    ancestral_war_song: str
    """祖灵战歌"""

    silver_glimmer: str
    """银光闪闪"""

    crystal_extraction: str
    """结晶萃取"""

    hundredfold_tempering: str
    """千锤百炼"""

    fearless_anvil: str
    """无惧之战砧"""

    withering_elegy: str
    """凋零的挽歌"""

    gentle_thunder: str
    """温和的雷鸣"""

    deep_nest_nightmare: str
    """深巢梦魇"""

    forest_dream: str
    """林间幻梦"""

    devouring_abyss: str
    """吞噬之渊"""

    scorching_domain: str
    """焚灼之域"""

    azure_thunder_guard: str
    """苍雷之卫"""

    blazing_flame_guard: str
    """烈炎之佑"""

    evergreen_shelter: str
    """常青之庇"""

    torrent_guard: str
    """湍流之守"""

    hill_frontier: str
    """丘薮之陲"""

    gale_guard: str
    """长风之护"""

    stone_shield: str
    """厚岩之盾"""

    frost_barrier: str
    """严寒之屏"""

    sun_moon_guard: str
    """日月之捍"""

    searing_guard: str
    """急炽之御"""


class CrisisRaidModule(_LangModuleBaseT):
    """crisis_raid — OCR 语言节点（值取自 zh_CN）"""

    title: str
    """危机讨伐"""

    chest: str
    """打开宝箱"""

    statistics: str
    """战斗统计"""

    mvp: str
    """MVP"""

    target: str
    """挑战目标"""

    enemies: str
    """击败当前敌人"""

    waves: str
    """击败敌人波次"""

    interact: str
    """领取奖励"""

    exit: str
    """退出副本"""

    exit_prompt: str
    """确定退出副本？"""

    confirm: str
    """确认"""

    stage_20101: str
    """码头大危机"""

    stage_30101: str
    """紧急悬赏"""

    stage_10101: str
    """声音太吵了"""

    stage_10102: str
    """危险的运输路线"""

    stage_20201: str
    """电光闪闪"""

    stage_30201: str
    """先把蝶群拨开"""

    stage_10201: str
    """管管奇波，救救草药"""

    stage_10202: str
    """被阻截的路线"""

    stage_20301: str
    """雷鸣阵阵"""

    stage_30301: str
    """逐风舞步"""

    stage_10302: str
    """顺路帮个忙"""

    stage_10305: str
    """我踩错地方了"""

    stage_10301: str
    """迷幻之舞"""

    stage_10303: str
    """猪王争霸"""

    stage_10304: str
    """好机会"""

    stage_20401: str
    """猪猪别撞我呀"""

    stage_30401: str
    """光线聚集"""

    stage_10402: str
    """锤子啊！！！"""

    stage_10405: str
    """想去那边"""

    stage_10401: str
    """新人的第一次"""

    stage_10403: str
    """吓唬一下就好"""

    stage_10404: str
    """抓住机会"""

    stage_20501: str
    """其实是我先惹的"""

    stage_30501: str
    """锤子啊！！！"""

    stage_10501: str
    """像样的猎物"""

    stage_10502: str
    """前段勘路"""

    stage_10503: str
    """……能不能留几只"""

    stage_10504: str
    """影响训练"""

    stage_10505: str
    """谁准你们乱跑"""

    stage_10506: str
    """机会难得"""

    stage_10507: str
    """太多光点"""

    stage_10508: str
    """按照书上所说"""

    stage_10509: str
    """我就是笑了它一下"""

    stage_10510: str
    """安静处理"""

    stage_20601: str
    """拿它们热身"""

    stage_30601: str
    """已确认目标"""

    stage_10601: str
    """外围清扫"""

    stage_10602: str
    """顺便采点草"""

    stage_10603: str
    """拿蝶练手"""

    stage_10604: str
    """太烫了，但我想吃"""

    stage_10605: str
    """……本来想捡海草"""

    stage_10606: str
    """别怪我没拦着"""

    stage_10607: str
    """暗焰兽太坏了"""

    stage_10608: str
    """白费了阳光"""

    stage_10609: str
    """卷土重来"""

    stage_10610: str
    """别惊扰太多"""


class ExampleModule(_LangModuleBaseT):
    """example — OCR 语言节点（值取自 zh_CN）"""

    confirm_button: str
    """确认"""

    cancel_button: str
    """取消"""


class HomeOrderModule(_LangModuleBaseT):
    """home_order — OCR 语言节点（值取自 zh_CN）"""

    praise_compass: str
    """恩赞星律罗盘"""

    fertility_compass: str
    """丰壤星律罗盘"""


class HomeProductionModule(_LangModuleBaseT):
    """home_production — OCR 语言节点（值取自 zh_CN）"""

    batch_duration: re.Pattern[str]
    """(?=[0-9])(?:([0-9]+)小时)?(?:([0-9]{1,2})分钟)?(?:([0-9]{1,2})秒)?"""

    queue_duration: re.Pattern[str]
    """(?=[0-9])(?:([0-9]{1,3})时)?(?:([0-9]{1,2})分)?(?:([0-9]{1,2})秒)?"""

    start_hatching: re.Pattern[str]
    """^开始孵化$"""

    hatch_unavailable: re.Pattern[str]
    """^(?:取消孵化|退出孵化队列|完成孵化)$"""

    hatch_card_prompt: re.Pattern[str]
    """^本次孵化将消耗[^*×xX0-9]+星结卡[*×xX]1[,，]?是否确认孵化[?？]?$"""

    no_upgrade_chance: re.Pattern[str]
    """升星概率[:：]?无"""

    prefer_low_quality: re.Pattern[str]
    """(?:优先低品质食材|优先低星(?:级)?食材)"""

    prefer_high_quality: re.Pattern[str]
    """(?:优先高品质食材|优先高星(?:级)?食材)"""


class HomeSalesModule(_LangModuleBaseT):
    """home_sales — OCR 语言节点（值取自 zh_CN）"""

    title: str
    """货品出售"""

    confirm_sale: re.Pattern[str]
    """^是否确认出售选中的货品[？?]?$"""

    confirm_materials: re.Pattern[str]
    """^确定售卖基础素材么"""

    confirm_button: re.Pattern[str]
    """^确[认定]$"""


class KiboHutModule(_LangModuleBaseT):
    """kibo_hut — OCR 语言节点（值取自 zh_CN）"""

    all_huts: str
    """所有小屋"""

    shiny: str
    """异色"""

    star_color: re.Pattern[str]
    """星彩|早彩"""

    flash: str
    """闪光"""

    confirm: str
    """确认"""

    filtering: re.Pattern[str]
    """奇波筛选中|筛选中"""

    evolve_title: str
    """奇波成长"""

    evolve_confirm_body: re.Pattern[str]
    """奇波成长不可逆转?[,，]?确认要继续吗[?？]?"""

    click_continue: str
    """点击继续"""

    click_end: str
    """点击结束"""

    hut_controls: re.Pattern[str]
    """移动奇波|整理小屋|放生|奇波小屋"""

    filter_heading: re.Pattern[str]
    """筛选范围|特殊奇波类型"""


class KiboPairModule(_LangModuleBaseT):
    """kibo_pair — OCR 语言节点（值取自 zh_CN）"""

    title: re.Pattern[str]
    """奇波好伙伴"""

    remaining_label: re.Pattern[str]
    """剩余.{0,4}(?:奇波|数量)"""


class KiboSurveyModule(_LangModuleBaseT):
    """kibo_survey — OCR 语言节点（值取自 zh_CN）"""

    activate: str
    """启用编队"""

    choose: str
    """角色选择"""

    codex: str
    """星临图志"""

    confirm: str
    """确认"""

    ecology: str
    """生态记录"""

    edit: str
    """快速编队"""

    entry_number: re.Pattern[str]
    """N[O0][.,。]?(\\d{1,3}[A-Z]?)(?!\\d)"""

    house: re.Pattern[str]
    """奇波小屋(\\d{1,2})号"""

    inactive: str
    """当前队伍预设尚未启用"""

    leave: str
    """直接退出"""

    level: str
    """调查等级提升"""

    level_exp: re.Pattern[str]
    """下一等级\\((\\d+)/(\\d+)\\)"""

    locked: str
    """与奇波相遇解锁该条目"""

    party: str
    """编队"""

    proceed: str
    """点击继续"""

    quick: str
    """快捷编队"""

    rare: re.Pattern[str]
    """珍迹"""

    reward: str
    """调查奖励"""

    save: str
    """确认编队"""

    skill: re.Pattern[str]
    """累计释放(?P<name>.+?)主动战斗技能(?P<goal>\\d{1,2})次"""

    skill_level: str
    """Lv."""

    squad_name: re.Pattern[str]
    """第([一二三四五六七八九十])小队"""


class LoginModule(_LangModuleBaseT):
    """login — OCR 语言节点（值取自 zh_CN）"""

    cpu_warning: re.Pattern[str]
    """(?i)Intel.*(?:13.*14|0x12B)"""

    resource_update: re.Pattern[str]
    """需要更新.*游戏资源|游戏资源.*需要更新|检测到更新内容[，,]?游戏即将重启|检测到游戏更新[，,]?(?:需要|请)重启游戏完成更新"""


class MapNamesModule(_LangModuleBaseT):
    """map_names — OCR 语言节点（值取自 zh_CN）"""

    area_100000: str
    """新芽山谷"""

    waypoint_1000001: str
    """狼嚎平原·星脉节点"""

    waypoint_1000002: str
    """倚风林地·星脉节点"""

    waypoint_1000003: str
    """雾叶密林·星脉节点"""

    waypoint_1000004: str
    """缘岩山地·星脉节点"""

    waypoint_1000005: str
    """迹影崖谷·星脉节点"""

    waypoint_1000011: str
    """灰石遗迹·简易节点"""

    waypoint_1000012: str
    """残迹深涧·简易节点"""

    waypoint_1000013: str
    """沐风小径·简易节点"""

    waypoint_1000014: str
    """风障山坞·简易节点"""

    waypoint_1000015: str
    """唤雷遗迹·简易节点"""

    waypoint_1000016: str
    """帝那图姆·简易节点"""

    waypoint_1000017: str
    """幽湾白陵·简易节点"""

    waypoint_1000100: str
    """夏露露村"""

    waypoint_1000101: str
    """弗利斯城邦"""

    waypoint_100101: str
    """日渡尘影·日渡塔遗迹"""

    waypoint_1001001: str
    """巨刺凶鸟"""

    waypoint_1001002: str
    """铁鬃霸主"""

    waypoint_1001003: str
    """角斗蜥"""

    waypoint_1001004: str
    """森彩灵蝶"""

    waypoint_1001005: str
    """怯影之翼"""

    area_101000: str
    """弗利斯城邦"""

    waypoint_1010002: str
    """融冬湖·星脉节点"""

    waypoint_1010003: str
    """弗利斯城·星脉节点"""

    waypoint_1010004: str
    """迷迹森林·星脉节点"""

    waypoint_1010005: str
    """终战之痕·星脉节点"""

    waypoint_1010001: str
    """贡多洛镇·简易节点"""

    waypoint_1010006: str
    """护林员之家·简易节点"""

    waypoint_1010007: str
    """缤纷巡游团·简易节点"""

    waypoint_1010008: str
    """花林幽境·简易节点"""

    waypoint_1010009: str
    """壬阳关·简易节点"""

    waypoint_1010010: str
    """执言者祭坛·简易节点"""

    waypoint_1010011: str
    """融冬飞瀑·简易节点"""

    waypoint_1010012: str
    """瀑布湖·简易节点"""

    waypoint_1010014: str
    """丰饶谷地·简易节点"""

    waypoint_1010013: str
    """委托·弗利斯城邦"""

    waypoint_1011001: str
    """雷冠牦"""

    waypoint_1011004: str
    """炎鬃霸主"""

    waypoint_1011002: str
    """幻域兽·柯瑞夏"""

    waypoint_1011003: str
    """幻域兽·阿玛尔蒂亚"""

    area_200000: str
    """夏露露村"""

    waypoint_2000001: str
    """夏露露村·星脉节点"""

    waypoint_2005003: str
    """委托·夏露露村"""

    area_701001: str
    """家园"""

    waypoint_70103: str
    """牧场"""

    waypoint_70104: str
    """主宅"""

    waypoint_70105: str
    """景观区"""

    waypoint_70106: str
    """中央广场"""


class MapUiModule(_LangModuleBaseT):
    """map_ui — OCR 语言节点（值取自 zh_CN）"""

    mount: re.Pattern[str]
    """^骑乘$"""

    flying: re.Pattern[str]
    """退出骑乘|提升高度|降低高度"""

    kibo_recall: re.Pattern[str]
    """唤回奇波"""

    kibo_summon: re.Pattern[str]
    """召出奇波"""

    marker_distance: re.Pattern[str]
    """(?i)^\\s*[0-9]{1,4}\\s*[m米]\\s*$"""

    region_title: re.Pattern[str]
    """冒险地图"""

    world_title: re.Pattern[str]
    """世界地图"""

    travel: re.Pattern[str]
    """^(?:传送|前往传送)$"""

    track: re.Pattern[str]
    """^(?:追踪|取消追踪)$"""

    locked: re.Pattern[str]
    """未解锁|尚未开启|尚未开放|暂未开放|未激活|未开启|未开放"""

    enter_home: re.Pattern[str]
    """(?:进入|前往)家园"""

    leave_home: re.Pattern[str]
    """离开家园"""

    ranch: re.Pattern[str]
    """前往牧场"""

    house: re.Pattern[str]
    """前往主宅"""

    garden: re.Pattern[str]
    """前往景观区"""

    square: re.Pattern[str]
    """前往中央广场"""

    world_level_1: str
    """初之星溯"""

    world_level_2: str
    """启之星泉"""

    world_level_3: str
    """跃之星涌"""

    world_level_4: str
    """莹之星洄"""

    world_level_5: str
    """灵之星流"""

    world_level_6: str
    """幽之星洋"""

    world_level_7: str
    """恒之星渊"""


class NavigationModule(_LangModuleBaseT):
    """navigation — OCR 语言节点（值取自 zh_CN）"""

    panel_exit: re.Pattern[str]
    """^(?:返回|关闭)$"""


class ResourceGatheringModule(_LangModuleBaseT):
    """resource_gathering — OCR 语言节点（值取自 zh_CN）"""

    egg_name: re.Pattern[str]
    """蛋|卵"""

    gather_result: re.Pattern[str]
    """(?i)^\\s*(?:GET|获得)\\s*[!！]?\\s*$"""

    blocked_label: re.Pattern[str]
    """伐木[场場]|元素祭[坛壇]|[寻尋][觅覓][潜潛][影景]|修[复復]|坐[骑騎]挑[战戰]|奇波[变變]身|建造|星[辉輝][矿礦][场場]|[采採]石[场場]|[采採]集小屋|[调調][查査]|商店|小[铺鋪舖]|[阅閱][读讀]|互[动動]|前往|(?<!千)[层層]|[触觸]摸花瓣|推[动動]|按[压壓]|[开開][启啟](?:玩法|挑[战戰]|祖[灵靈][试試][炼煉])|[进進]入[试試][炼煉]|[双雙]人交互|[采採][矿礦][场場]|[对對][话話]|投食[点點]|[开開]始|看[书書]|深藏器中[·・•‧]?[乌烏]咪|藏在[这這][里裡裏]|堆[叠疊]抱枕|[继繼][续續]前[进進]|下一[阶階]段|[结結]束教程|退出副本"""


class SkipDialogModule(_LangModuleBaseT):
    """skip_dialog — OCR 语言节点（值取自 zh_CN）"""

    skip_story_prompt: re.Pattern[str]
    """跳过.{0,6}剧情"""


class WeeklyModule(_LangModuleBaseT):
    """weekly — OCR 语言节点（值取自 zh_CN）"""

    title: str
    """往厄残影"""

    region: str
    """地区委托"""

    solo: str
    """单人挑战"""

    start: str
    """开始委托"""

    claim: str
    """领取结算"""

    rewards: str
    """宝箱奖励"""

    failed: str
    """CHALLENGEFAILED"""

    boss_1: str
    """暗焰兽"""

    boss_2: str
    """双翼之舞"""

    boss_3: str
    """灾陨者"""


class _LangAccessorTyped:
    """self.lang 的类型化声明（仅类型提示，运行时由 __getattr__ 动态加载）"""

    abyss: AbyssModule
    abyss_survey: AbyssSurveyModule
    chiyo: ChiyoModule
    cloud_route: CloudRouteModule
    commission: CommissionModule
    crisis_raid: CrisisRaidModule
    example: ExampleModule
    home_order: HomeOrderModule
    home_production: HomeProductionModule
    home_sales: HomeSalesModule
    kibo_hut: KiboHutModule
    kibo_pair: KiboPairModule
    kibo_survey: KiboSurveyModule
    login: LoginModule
    map_names: MapNamesModule
    map_ui: MapUiModule
    navigation: NavigationModule
    resource_gathering: ResourceGatheringModule
    skip_dialog: SkipDialogModule
    weekly: WeeklyModule
