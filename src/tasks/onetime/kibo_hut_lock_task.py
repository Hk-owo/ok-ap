"""奇波小屋属性保护、筛选清理和进化。只根据当前画面决定是否输入。"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from ok import WaitFailedException

try:
    import opencc

    _T2S = opencc.OpenCC("t2s")  # 繁体 -> 简体，统一名字比较
except Exception:  # opencc 不可用时退化为仅去空白/大小写归一
    _T2S = None

from src.core.base_game_task import BaseGameTask
from src.core.detector.ocr_detector import OcrPoll
from src.data.kibo_evolution import Evolution, evolution_for
from src.data.page import page_main
from src.icons import Icons
from src.interaction.key import hold_key

# 工作模式：三种模式互斥，各自单独运行、不联动。
# key 保留 ⚠️ 前缀以兼容用户已保存的配置；界面文案通过 i18n 去掉警示符号。
WORK_MODE_KEY = "⚠️工作模式"
MODE_ATTR = "属性/名字管理"
MODE_CLEAN = "筛选清理"
MODE_EVOLVE = "奇波进化"
WORK_MODES = (MODE_ATTR, MODE_CLEAN, MODE_EVOLVE)

# 属性模式每格扫描结果：分别报告上锁/解锁，避免把两种方向的变更都算成「已锁定」。
SLOT_LOCKED = "locked"
SLOT_UNLOCKED = "unlocked"
SLOT_UNCHANGED = ""


# 进化结果：数值=已证实完成次数；requested/unknown 供安全恢复核对游戏状态。
# 继承 int 保持既有调用方（``count += result``）与测试兼容。
class EvolveResult(int):
    requested: int
    unknown: int

    def __new__(cls, confirmed: int, requested: int, unknown: int) -> EvolveResult:
        obj = super().__new__(cls, confirmed)
        obj.requested = requested
        obj.unknown = unknown
        return obj


# 筛选清理模式配置项。
FILTER_TYPE_KEY = "清理类型"
FILTER_UNLOCK_KEY = "⚠️解锁单独异色/星彩"  # 与属性模式的解锁开关分开，避免串台
# 独立 key 避免与属性模式的「我已了解解锁风险」串台；界面文案由 i18n 显示为同名。
FILTER_CONFIRM_KEY = "⚠️我已了解清理风险"
# 名字保护名单：这些名字的奇波会被强制上锁（即使单独异色/星彩也不解锁）。
# 与属性模式的 NAME_CONFIG_KEY 分开，避免两种模式串台。
# key 保持"不解锁"措辞不变，避免已填名单的用户配置丢失；描述里明确"强制上锁"。
FILTER_NAME_KEY = "名字保护（逗号分隔，不解锁）"
FILTER_TYPES = ("异色", "星彩", "异色和星彩")
BOTH_TYPES = "异色和星彩"
# 奇波进化二次确认：进化不可逆，需同时开启「执行进化」+「我已了解风险」才运行。
EVOLVE_ENABLE_KEY = "⚠️执行奇波进化"
EVOLVE_CONFIRM_KEY = "⚠️我已了解进化不可逆风险"
EVOLVE_MATERIAL_KEY = "允许消耗进化材料"

# 配置键与 OCR 区域一一对应。坐标以 800x450 为基准，运行时按分辨率换算。
STAT_KEYS = ("生命", "攻击", "防御", "破韧值", "暴击率", "超限强度")
GRADE_OPTIONS = ("关闭", "D", "C", "B", "A", "S", "SS", "SSS")
GRADE_RANK = {grade: rank for rank, grade in enumerate(GRADE_OPTIONS)}
# 按名字上锁：用户填的名字用中文逗号或英文逗号分隔。
NAME_CONFIG_KEY = "按名字上锁（逗号分隔）"
# 永不解锁名单：用户手动锁定、想保留的奇波填这里。这是可验证的解锁保护规则——
# 画面只能看到「当前是否锁定」，无法区分锁定来源，故不假称「手动锁定自动除外」，
# 而是由用户显式列出受保护个体，解锁前逐一核对（审查意见）。
NEVER_UNLOCK_KEY = "永不解锁名单（逗号分隔）"
WEEKLY_BOSS_KEY = "预设：上锁周本奇波"
RARE_PRESET_KEY = "预设：上锁珍迹奇波"
# 周本/珍迹预设名字：必须用各服客户端原文，不能只写简中。
# 审查意见(P1)：日服 OCR 读「アマルテイア」时，只含简中的预设匹配不到，
# 已锁的周本奇波会被当成普通奇波解锁。名字判定与写入复核共用同一份列表。
# 原文来源：i18n_src/game_text.json（幻域兽·阿玛尔蒂亚/柯瑞夏）+ 日服 pet 表
# （アマルテイア/セレーシャ/モフリーネ/ネビュリオン）。归一化会去「·・」并
# 繁转简，因此只需收录各服核心名字， OCR 带前缀（幻域兽/幻域獣）也能命中。
WEEKLY_BOSS_NAMES = (
    "阿玛尔蒂亚",
    "阿瑪爾蒂亞",
    "アマルテイア",
    "柯瑞夏",
    "セレーシャ",
)
RARE_PRESET_NAMES = (
    "绒心布里尼",
    "絨心布里尼",
    "モフリーネ",
    "星云伊欧",
    "星雲伊歐",
    "ネビュリオン",
)

# OCR 常把花体 S/SS/SSS 读成单个 S；字母表用于识别普通等级。
_GRADE_RE = re.compile(r"^(SSSS|SSS|SS|S|[A-D])")
# 页码固定为左下角标题开头的两位数字（可改名的是后面的名字，页码不可改）。
# 必须锚定文本开头：像「仓库16」这类标题里出现的数字不是页码；再取前两位，
# 使「16 123」「08123」仍只解析出 16 / 8。页码体系 01-80，越界一律 None。
_PAGE_RE = re.compile(r"^(\d{2})")
_PAGE_MIN, _PAGE_MAX = 1, 80

# 六维标签+数值在详情面板上的位置（800x450 基准）：
# 生命在上、攻击在右上、防御在右下、破韧在下、暴击在左下、超限在左上。
_GRADE_BOXES = {
    "生命": (548, 115, 583, 135),
    "攻击": (587, 144, 633, 171),
    "防御": (579, 198, 619, 221),
    "破韧值": (525, 217, 563, 240),
    "暴击率": (479, 190, 527, 213),
    "超限强度": (475, 148, 523, 171),
}
# 锁定图标：金色实心为已锁定，灰色为未锁定。
_LOCK_BOX = (642, 58, 664, 79)
_LOCK_CLICK = (653, 70)
# 奇波名字栏：详情面板顶部深色圆角条（名字 + 铅笔图标 + 等级数字）。
# 1080p 时在 x=1464 截止。等级右对齐，多位数字会向左延伸，截到一半
# 会使同一只奇波在前后帧读出不同的名字，导致锁定前复核失败。
_NAME_BOX = (527, 58, 610, 78)
# 奇特图标行：详情面板顶部"等级+数值"右侧，闪光(金)/异色(淡紫兔)/星彩(蓝紫圆)
# 三个图标从固定起点紧凑排列（有几个就排几个）。普通奇波该区域为纯背景色，
# 无任何彩色像素；有任一奇特图标时出现高饱和彩色像素。实机校准：
# 原图 x[1495,1575) y[98,142)，换算 800x450 基准约 (623,41,656,59)。
# 样本实测：普通奇波彩色像素=0，奇特（含异色低饱和淡紫）>800，阈值取 30。
_RARE_ICON_BOX = (623, 41, 656, 59)
_RARE_ICON_MIN = 30  # 高饱和彩色像素数阈值，超过即判定为奇特奇波

# ── 筛选清理模式专用常量 ──
# 详情顶部图标行「第一位」图标（闪光星所在位）。基准 800x450。
# 实机：原图 x[1490,1535) y[95,150) 换算约 (621,40,640,63)。
# 图标紧凑左对齐：有闪光星时它占据首位（金色 H8-35），无闪光星时首位是
# 异色兔头(淡紫)/星彩调色板(蓝紫)，金色像素为 0。
_FLASH_BOX = (621, 40, 640, 63)
_FLASH_GOLD_MIN = 50  # 金色像素超过此值判定为闪光（实机有星≈374，无星=0）
# 网格 ROI（基准），用于下滑到底的帧差判定；只取左侧网格，避开右侧详情面板立绘动画。
_GRID_ROI = (42, 40, 479, 375)
_GRID_DIFF_MEAN = 3.0  # 到底时 mean≈0.5，滚动时≈35
_GRID_DIFF_COUNT = 20000  # 到底时 changed≈6k，滚动时≈36万
# 漏斗筛选按钮（基准）：原图约 (530,1000)。
_FUNNEL_CLICK = (221, 417)
# 筛选面板可滚动区域中心（基准），用于滚轮定位。
_PANEL_SCROLL = (688, 222)
# 筛选面板 OCR 区域（基准）：右侧面板。
_PANEL_BOX = (517, 25, 800, 425)
# 筛选完成后关闭面板的返回箭头（基准）：原图约 (1872,30)。
_BACK_CLICK = (780, 12)
_FILTER_TYPE_BUTTONS = ("异色", "星彩", "闪光")
_OCR_LANG_KEYS = {
    "所有小屋": "all_huts",
    "异色": "shiny",
    "星彩": "star_color",
    "闪光": "flash",
    "确认": "confirm",
    "筛选中": "filtering",
}
# 页码框：从锁定图标右侧起，只覆盖"NN 名字"标题行。起点 x=45 跳过锁定图标
# （旧值 x=25 会把图标 OCR 成 '8'，与页码拼成 '815...' 导致页码识别错误）。
# 名字可任意改名/含数字/留空，均不影响：页码始终是开头两位数字。
_PAGE_BOX = (45, 406, 150, 428)
# 奇波小屋入口图标（右上角兔子，对应默认快捷键 P）。图标右上角红点有时不出现，
# 故不依赖红点定位，用固定相对坐标点击；进入后核对页码和小屋控件。
_HUT_ICON_CLICK = (742, 20)
# 主界面模板命中后，核对右上角入口区域是否有可见内容。
_HUT_ICON_BOX = (722, 4, 764, 40)
# 奇波格子中心（800x450 基准，6 列 x 5 行）。属性模式沿用此坐标（已实机验证）。
_GRID_COLUMNS = (67, 137, 208, 278, 348, 419)
_GRID_ROWS = (59, 133, 208, 282, 356)
# 筛选清理专用：不再用固定行坐标点击。
# 实机根因：旧代码按固定行（46/114/182/250/314/382 = 立绘中心）点击，但奇波下方
# 的「等级数字牌」实际在 y≈90/158/226/294/362。下滑后整块网格会平移任意距离，
# 固定行坐标就会点错格；最底行较矮的奇波立绘够不到固定行，也会被"点空气"。
# 现在从实时帧检测每个数字牌中心（深色横条 + 白色数字），据此逐只点击：
# 下滑后重新检测即可自动跟随，矮奇波只要有数字牌就能命中，没数字牌就不点。
_CLEAN_GRID_COLUMNS = _GRID_COLUMNS  # 列位置稳定，仍用于按列聚类；行完全动态检测
_CLEAN_GRID_ROWS = (46, 114, 182, 250, 314, 382)  # 保留仅作配置展示/兼容，点击不再使用
# 数字牌检测 ROI（基准）：覆盖网格，避开右侧详情面板与底部工具栏。
# 底栏从 y=400 开始，“奇波筛选中”和页码本身也有高对比度笔画。
_BADGE_DETECT_ROI = (42, 40, 479, 400)
# 数字牌深色条像素：低饱和深灰（实机 S<80、V<150，空格/草地不满足）。
_BADGE_DARK_V = 150
_BADGE_DARK_S = 80
# 每列数字牌检测窗口（基准）：相对列中心左 15、右 30、上下 ±6。
# 数字牌在立绘右下方，窗口偏右覆盖等级圈+数字条；窄高度只取数字牌那一行。
_BADGE_CELL_LEFT = 15
_BADGE_CELL_RIGHT = 30
_BADGE_CELL_HALF_H = 6
# 单格深灰占比阈值：实机有数字牌约 0.18-0.45，空格/草地接近 0。
_BADGE_CELL_DARK_MIN = 0.18
# 数字牌格子内最小灰度极差：暗底+亮数字才有此对比，纯色灰屏为 0（防误检）。
_BADGE_CELL_CONTRAST_MIN = 60
# 相邻两行数字牌的间距（基准像素）：实机约 68px，用于搜索整块网格的行相位。
_BADGE_ROW_SPACING = 68
# 点击点相对数字牌中心的上移量（基准）：落在立绘/底座上，属于整张奇波卡片。
_BADGE_CLICK_UP = 20
# 选中卡片高亮检测：实机点中后该卡背景出现淡青色矩形高亮（H75-105、中低饱和、
# 高亮度），相邻未选中卡片 cyan 占比约 0-5%，选中的约 18-38%。用「选中状态」而非
# 名字变化判断点击是否生效，同名不同个体也能逐只处理（审查意见）。
_SELECT_CARD_HALF_W = 30
_SELECT_CARD_TOP = 50
_SELECT_CARD_BOTTOM = 5
_SELECT_CARD_CYAN_MIN = 0.12
_SELECT_CARD_LIGHT_MIN = 0.15
_SELECT_CARD_GLOW_MIN = 0.02
# 筛选面板类型按钮选中态：实机选中按钮灰度<110 占比≈0.275，未选中=0.000。
_FILTER_BTN_DARK_MIN = 0.10
# 类型按钮 OCR box 向四周扩展的基准像素，让裁剪覆盖整个按钮（含深色背景）。
_FILTER_BTN_PAD = 8
# 有奇波判定：格子中心深色描边像素占比阈值。实机空格严格 0%，有奇波最低 1.5%、
# 多数 8-25%，取 1% 可稳定区分（见 tests/test_kibo_filter_clean.py）。
_SLOT_DARK_MIN = 0.01
# 网格停稳判定：滚动动画结束后相邻帧网格 ROI 的 mean/changed 都极小。
_GRID_STABLE_MEAN = 0.6
_GRID_STABLE_COUNT = 2000

# ── 奇波进化模式专用常量 ──
# 可进化红点：奇波卡片右上角的小红色圆形感叹号（实机帧直径约 14-15px，
# 面积 70-110，高饱和红 H<12 或 H>170、S>140、V>150）。点红点本身即可选中
# 该奇波并让详情面板出现进化图标（已实机验证：点 6823 红点详情切到 6823）。
# 检测限定在网格区（避开详情面板与底部栏），返回基准 800x450 坐标。
_EVO_DOT_ROI = (0, 0, 500, 396)  # 基准：帧 x<1200,y<950 对应范围
_EVO_DOT_AREA_MIN = 60
_EVO_DOT_AREA_MAX = 130
_EVO_DOT_WHITE_MIN = 11
_EVO_DOT_WHITE_MAX = 22
# 详情面板「进化图标」区（基准）：名字栏左侧圆形图标。实机帧 (1195-1265,120-205)
# 换算基准约 (498,50,527,85)。可进化=棕圆+青/黄闪电（青 H75-105、黄 H18-40 高饱和），
# 不可进化/最终阶段=棕圆+白火焰（没有青色闪电）。
# 实测可进化 cyan≈123-179/yellow≈18-215；二次进化图标信号会明显变弱
# （实机截图 cyan≈21/yellow≈7，仍清晰可见青黄闪电）；不可进化 cyan≈0-2。
# 注意：图标底色本身就是棕色，部分奇波的棕圆在高光下会产生 yellow≈30+，
# 因此绝不能用「青+黄合计」单阈值判定——这会把最终阶段奇波误判为可进化。
# 判据：青色闪电必须达标（最终阶段/不可进化均接近 0），黄色只需少量佐证，
# 不能把黄色阈值设高，否则会漏掉二次进化。
_EVO_ICON_BOX = (497, 50, 528, 86)
_EVO_ICON_CLICK = (512, 68)  # 基准：进化图标中心（帧约 1222,162），点它触发进化
_EVO_ICON_CYAN_MIN = 10  # 青色闪电像素最低数（最终阶段/不可进化均为 0-2）
_EVO_ICON_YELLOW_MIN = 3  # 黄色闪电最低佐证（只排除「只有棕底」的假阳性）
# 进化动画过场：不同奇波颜色各异（实见过深绿、橙红等），不能用固定色相判断。
# 颜色无关判据：动画满屏高饱和，全屏饱和度均值远高于普通界面。
# 实机：普通小屋/弹窗 sat_mean≈25-28，进化动画 sat_mean≈134。
_EVO_ANIM_SAT_MEAN_MIN = 70  # 全屏饱和度均值阈值（颜色无关）：动画远高于普通 UI
_EVO_ANIM_SAT_MIN = 0.55  # 兼容旧的高饱和橙红像素占比阈值
# 翻页右箭头（基准）：帧约 (1090,490)。点一次翻到下一页小屋。
_EVO_NEXT_PAGE_CLICK = (454, 204)

# 花体等级判定：SSS 花体带紫/粉色（HSV H 130-179），S/SS 为金色（H 8-30）。
# 金色花体带深棕色描边，而数值是纯金色细线；用描边宽度区分 S/SS 可避开数值干扰。
# 基准分辨率 800x450 下，实测单 S 描边宽约 6.7，SS 约 11.2。
_PURPLE_MIN = 60  # 紫色像素数超过此值判定为 SSS
_SS_WIDTH_BASE = 8.5  # 深棕描边宽度基准（800x450），超过判为 SS
_OUTLINE_BLANK = 3  # 花体描边连续断开的列数阈值，超过则视为花体结束（其后是数值）


def parse_grade(text: str) -> str | None:
    """从 OCR 文本开头提取等级，例如 ``S1,970`` -> ``S``。"""
    match = _GRADE_RE.match(text.strip())
    if not match:
        return None
    grade = match.group(1)
    return "S" if grade == "SSSS" else grade


def glyph_outline_width(pixels: np.ndarray) -> int:
    """返回花体左侧深棕描边的连续宽度（像素列数），不含右侧数值。

    金色花体（S/SS）有一圈深棕色描边，而数值是纯金色细线、无此描边。
    从最左描边列起累计，遇连续 ``_OUTLINE_BLANK`` 列无描边即视为花体结束。
    """
    b, g, r = cv2.split(pixels.astype(int))
    outline = (r > 60) & (r < 160) & (g > 30) & (g < 110) & (b < 80) & (r > g + 15) & (g > b + 10)
    proj = outline.sum(axis=0)
    cols = np.where(proj >= 2)[0]
    if not len(cols):
        return 0
    start = int(cols[0])
    end = start
    blank = 0
    for i in range(start, proj.shape[0]):
        if proj[i] < 2:
            blank += 1
            if blank >= _OUTLINE_BLANK:
                break
        else:
            blank = 0
            end = i
    return end - start + 1


def grade_from_pixels(text: str, pixels: np.ndarray, scale: float) -> tuple[str | None, str]:
    """结合 OCR 文本与花体像素判定等级。

    返回 ``(等级, 原始OCR文本)``。OCR 常把花体 S/SS/SSS 读成单个 ``S``，
    此时用花体像素还原等级：紫色花体为 SSS，否则按深棕描边宽度区分 S 与 SS。
    描边特征不受右侧金色数值干扰，解决了数值紧贴花体时误判为 SS 的问题。

    ``scale`` 为相对 800x450 基准的缩放系数（当前分辨率宽度 / 800）。
    """
    raw = text.strip()
    grade = parse_grade(raw)
    if pixels is None or pixels.ndim != 3 or pixels.shape[2] < 3:
        return grade, raw
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    h, sat, value = cv2.split(hsv)
    colorful = (sat > 70) & (value > 100)
    purple = int(np.count_nonzero(colorful & (h >= 130) & (h <= 179)))
    width_base = glyph_outline_width(pixels) / scale
    # 只有 OCR 读到 S 开头、或 OCR 只读到数字(花体被漏读)时，才用像素兜底。
    # 普通等级 A-D 直接信任 OCR。
    if grade not in ("S", None):
        return grade, raw
    if purple > _PURPLE_MIN:
        return "SSS", raw
    if width_base <= 0:
        return grade, raw
    return ("SS" if width_base >= _SS_WIDTH_BASE else "S"), raw


def parse_page(text: str) -> int | None:
    """从标题 OCR 文本提取页码，例如 ``08 奇波小屋`` -> ``8``。

    小屋名字可被玩家任意改名（文字、数字、留空均可），页码固定是标题开头
    两位数字。这里只取文本开头连续数字的前两位，并校验 01-80 范围，因此：
    - ``16 123`` / ``08123``（名字改为数字、OCR 去空格）-> 16 / 8
    - ``08奇波小屋`` -> 8
    - ``仓库16``（数字不在开头）-> None
    - ``99``（越界）-> None
    - ``允许完全访问``（无页码的噪声）-> None
    """
    match = _PAGE_RE.match(text)
    if not match:
        return None
    digits = match.group(1)
    page = int(digits)
    return page if _PAGE_MIN <= page <= _PAGE_MAX else None


def matches_requirement(grades: dict[str, str], requirement: dict[str, str]) -> bool:
    """任一项达到设定等级即返回 True；设为「关闭」的项不参与判定。"""
    return any(
        grade in GRADE_RANK
        and requirement.get(stat, "关闭") != "关闭"
        and GRADE_RANK[grade] >= GRADE_RANK[requirement[stat]]
        for stat, grade in grades.items()
    )


def normalize_name(text: str) -> str:
    """归一化名字用于比较：繁体转简体、英文小写、去空白与常见噪声。

    - 繁中玩家填「阿瑪爾蒂亞」与简中「阿玛尔蒂亚」视为同一只；
    - 英文忽略大小写与空格；
    - 日文假名/日文服务器 OCR 不保证，不建议依赖名字锁定。
    铅笔图标/性别符号等 OCR 噪声一并去掉。
    """
    if not text:
        return ""
    if _T2S is not None:
        text = _T2S.convert(text)
    text = text.lower()
    # 去空白、重命名铅笔、性别符号与常见标点。
    return re.sub(r"[\s✎✏♀♂·・.,，。!！?？\-_/\\'\"()（）]", "", text)


def parse_name_targets(text: str) -> list[str]:
    """解析用户填入的名字列表，中文逗号「，」与英文逗号「,」都可分隔。

    空项被忽略；返回值已归一化，供子串匹配使用。
    """
    if not text:
        return []
    return [name for part in re.split(r"[,，]", text) if (name := normalize_name(part))]


def slot_action(ok: bool, action: str) -> str:
    """把底层 点击是否产生变更 转换成可分别统计的槽位动作。"""
    return action if ok else SLOT_UNCHANGED


def name_matches(ocr_name: str, targets: list[str]) -> bool:
    """OCR 名字命中任一目标即 True；用子串匹配以兼容前缀。

    例如目标「森彩灵蝶」能命中「星彩森彩灵蝶」「异色森彩灵蝶」。
    """
    normalized = normalize_name(ocr_name)
    return bool(normalized) and any(target in normalized for target in targets)


def lock_state(pixels: np.ndarray | None) -> bool | None:
    """只认锁图标的金色填充或灰白色笔画。背景、遮挡和微弱金色均不可操作。"""
    if pixels is None or pixels.ndim != 3 or pixels.shape[2] < 3 or min(pixels.shape[:2]) < 8:
        return None
    h, sat, value = cv2.split(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV))
    height, width = value.shape
    # 锁身和锁梁位于按钮中央。按整框统计时，缩放后的金锁可能只占 5%。
    center = np.s_[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    gold = (h >= 8) & (h <= 35) & (sat > 80) & (value > 180)
    locked = bool(gold.any())
    if locked:
        strokes = gold[center]
    else:
        # 半透明灰锁和底板在亮背景上都可能高于 125。横向顶帽提取比两侧底板
        # 更亮的笔画。金锁切换时露出的纯白底板不算灰锁。
        kernel = np.ones((1, 2 * (width // 3) + 1), np.uint8)
        contrast = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, kernel)
        strokes = ((sat < 65) & (value > 125) & (value < 245) & (contrast >= 25))[center]
    # 同时检查面积和横纵覆盖范围，避免把零星金色或遮挡边缘当作完整图标。
    if strokes.mean() < 0.18 or strokes.any(axis=1).mean() < 0.55 or strokes.any(axis=0).mean() < 0.35:
        return None
    return locked


def locked_from_pixels(pixels: np.ndarray | None) -> bool:
    return lock_state(pixels) is True


def is_rare_from_pixels(pixels: np.ndarray | None) -> bool | None:
    """奇特图标行出现彩色像素即判定为奇特奇波（异色/闪光/星彩任一）。

    三种图标（金色闪光星、淡紫兔子异色、蓝紫渐变星彩）都会在该区域产生
    高饱和彩色像素；普通奇波的该区域是纯背景灰绿色，彩色像素为 0。实机
    样本：普通=0，奇特大都>800（含饱和度较低的淡紫异色），阈值 30 可覆盖
    单独异色/闪光/星彩及闪光异色、闪光星彩等全部组合。
    """
    if pixels is None or not pixels.size or pixels.ndim != 3 or pixels.shape[2] < 3:
        return None
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    # 宽松阈值覆盖淡紫异色（饱和度均值约 77，个别低至 26）。
    colorful = (hsv[:, :, 1] > 25) & (hsv[:, :, 2] > 80)
    count = np.count_nonzero(colorful)
    if count > _RARE_ICON_MIN:
        return True
    # 残缺图标、深色遮挡都不能证明是普通奇波。
    return None if count or hsv[:, :, 2].max() <= 80 else False


def flash_state_from_pixels(pixels: np.ndarray | None) -> bool | None:
    """筛选清理：首位图标状态。True=闪光，False=确认无闪光，None=识别不确定。

    审查意见：旧实现裁剪无效与「确认不闪光」共用 False，可能把图片读不到
    当成不闪光而解锁受保护奇波。现在图标彩色像素不足时返回 None，调用方
    必须跳过解锁。
    """
    if pixels is None or pixels.size == 0 or pixels.ndim != 3 or pixels.shape[2] < 3:
        return None
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    h, sat, value = cv2.split(hsv)
    gold = (h >= 8) & (h <= 35) & (sat > 60) & (value > 140)
    if np.count_nonzero(gold) > _FLASH_GOLD_MIN:
        return True
    # 残缺星形、过渡动画或杂色都不能证明是单独异色/星彩。要求蓝紫图标本身可见。
    purple = (h >= 95) & (h <= 165) & (sat > 25) & (value > 90)
    if gold.any() or purple.mean() < 0.07:
        return None
    return False


def flash_from_pixels(pixels: np.ndarray | None) -> bool:
    """兼容旧接口：只返回「是否闪光」，不确定按 False 处理。"""
    return flash_state_from_pixels(pixels) is True


def grid_changed(before: np.ndarray | None, after: np.ndarray | None) -> bool:
    """筛选清理：下滑前后的网格画面是否发生实质变化（还有更多奇波可看）。"""
    if before is None or after is None:
        return True
    if before.shape != after.shape:
        return True
    diff = cv2.absdiff(before, after)
    mean = float(diff.mean())
    changed = int(np.count_nonzero(diff.max(axis=2) > 30))
    return mean > _GRID_DIFF_MEAN and changed > _GRID_DIFF_COUNT


def slot_has_kibo(pixels: np.ndarray | None) -> bool:
    """筛选清理：格子中心区域是否存在奇波立绘（深色描边像素占比）。

    实机满屏帧实测：空格子严格 0%，有奇波最低约 1.5%、多数 8-25%；
    草地/纯背景虽然高饱和，但深色（V<110）占比为 0，不会误判。用于点击前
    确认该格确实有奇波，避免固定坐标盲点导致"点空气"。
    """
    if pixels is None or not pixels.size or pixels.ndim != 3 or pixels.shape[2] < 3:
        return False
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    dark_ratio = float((hsv[:, :, 2] < 110).mean())
    return dark_ratio > _SLOT_DARK_MIN


def _badge_region(frame: np.ndarray, x: float, y: float) -> tuple[slice, slice]:
    # 检测和复核必须使用完全相同的缩放、亚像素取整与边界。
    h, w = frame.shape[:2]
    return (
        slice(max(0, int((y - _BADGE_CELL_HALF_H) * h / 450)), int((y + _BADGE_CELL_HALF_H) * h / 450)),
        slice(max(0, int((x - _BADGE_CELL_LEFT) * w / 800)), int((x + _BADGE_CELL_RIGHT) * w / 800)),
    )


def _badge_score(dark, light, gray) -> float:
    if not gray.size or int(np.ptp(gray)) < _BADGE_CELL_CONTRAST_MIN or light.mean() < 0.004:
        return 0.0
    return float(dark.mean())


def slot_has_number_badge(pixels: np.ndarray | None, *, tight: bool = False) -> bool:
    """同时要求深色底与亮色笔画。纯灰和没有数字的深色阴影不能作为点击依据。"""
    if pixels is None or not pixels.size or pixels.ndim != 3 or pixels.shape[2] < 3:
        return False
    _, sat, value = cv2.split(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV))
    dark = (value < _BADGE_DARK_V) & (sat < _BADGE_DARK_S)
    light = (value > 185) & (sat < 70)
    if tight:
        return _badge_score(dark, light, cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)) > _BADGE_CELL_DARK_MIN
    return bool(dark.mean() > 0.03 and light.mean() > 0.003)


def selected_card_from_pixels(pixels: np.ndarray | None) -> bool:
    """判断一张奇波卡片是否处于「选中」高亮态（实时画面，非截图模板）。

    实机点中卡片后背景变为淡青色矩形，未选中卡片仍是普通草地。用该状态确认
    点击生效，避免用「详情名字是否变化」判断：同种奇波名字相同，相邻两只点击
    成功后名字不变，会被旧逻辑误判点空气并反复偏移（审查意见）。
    """
    if pixels is None or pixels.size == 0 or pixels.ndim != 3 or pixels.shape[2] < 3:
        return False
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    hue, sat, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    cyan = (hue >= 75) & (hue <= 105) & (sat >= 25) & (value >= 150)
    light = (value >= 220) & (sat <= 60)
    # 浅青色场景在未选中时也可能有 25% 的青色和 74% 的亮色。底座附近的
    # 选中光效蓝、绿通道都亮，单看 HSV 的最大通道会把偏绿的背景也算进去。
    glow = cyan & light & (pixels[:, :, 0] >= 225) & (pixels[:, :, 1] >= 225)
    return (
        float(cyan.mean()) >= _SELECT_CARD_CYAN_MIN
        and float(light.mean()) >= _SELECT_CARD_LIGHT_MIN
        and float(glow.mean()) >= _SELECT_CARD_GLOW_MIN
    )


def filter_type_selected_from_pixels(pixels: np.ndarray | None) -> bool:
    """筛选面板类型按钮是否为「选中」态（深色高亮），纯画面判据。

    实机证据（dev_frames/special_after_pick.png）：「特殊奇波类型」行中，选中的
    「异色」按钮是深蓝黑底，灰度<110 的像素占比约 0.275；未选中的「星彩」「闪光」
    是白色底，深色占比为 0.000。据此可验证"本轮确实选中了目标类型"，且检查
    其它类型按钮为非选中态即可排除旧筛选条件残留（审查意见）。
    """
    if pixels is None or pixels.size == 0 or pixels.ndim != 3 or pixels.shape[2] < 3:
        return False
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    return float((gray < 110).mean()) > _FILTER_BTN_DARK_MIN


def detect_badge_centers(frame: np.ndarray | None, *, paged: bool = False) -> list[tuple[float, float]]:
    """筛选清理：从实时帧检测每个奇波的「等级数字牌」中心（800x450 基准坐标）。

    返回按 (行, 列) 排序的 ``[(x, y), ...]``。这是点击目标的唯一来源：数字牌
    一定紧贴奇波卡片，且「没奇波就没数字」，因此只点检测到的位置，绝不会点空气，
    也不受滚动后网格整体平移的影响。

    检测不使用任何用户截图做模板：
    - 数字牌是低饱和深灰横条（S<80、V<150），空格/草地不满足；
    - 6 列位置稳定，行按约 68px 等间距排列，但整体行相位随滚动任意平移。
      因此在 ROI 内搜索行相位：取"命中格子最多"的相位作为当前行网格，再对每个
      (列, 行) 窗口独立判断深灰占比是否达标。这样：
      1. 滚动后相位自动跟随，行位置完全动态；
      2. 矮奇波（立绘小但仍有数字牌）也能命中；
      3. 某行只有 1 只奇波（筛选结果稀疏）也能识别，因为它按格独立判断；
      4. 空格/草地深灰占比接近 0，绝不返回，也就不会点空气。
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    dark = ((val < _BADGE_DARK_V) & (sat < _BADGE_DARK_S)).astype(np.uint8)
    # 审查意见(P1)：纯色画面（如加载中的灰屏）每个格子都满足"深灰占比"，
    # 曾被当成 36 张数字牌、触发 288 次空点。真实数字牌是"深色条 + 白色数字"，
    # 格子内必有局部对比（既有暗像素也有亮笔画）。用格子内灰度极差作为必备证据，
    # 纯色/无数字特征的区域一律不得分。
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    numbers = (val > 185) & (sat < 70)
    _rx1, ry1, _rx2, ry2 = _BADGE_DETECT_ROI

    def cell_score(column: float, y: float) -> float:
        area = _badge_region(frame, column, y)
        return _badge_score(dark[area], numbers[area], gray[area])

    columns = _CLEAN_GRID_COLUMNS
    best_cells: list[tuple[float, float]] = []
    best_key: tuple[int, float] = (0, 0.0)
    # 搜索行相位（基准像素），步长 0.5 足以把行中心落在数字牌上。
    # 筛选列表行距 68。普通小屋是五行固定网格，行距约 74.25，不能沿用筛选列表的相位。
    spacing = (_GRID_ROWS[-1] - _GRID_ROWS[0]) / (len(_GRID_ROWS) - 1) if paged else _BADGE_ROW_SPACING
    for phase in np.arange(0, spacing, 0.5):
        rows = [round(y, 1) for y in np.arange(ry1 + phase, ry2 - _BADGE_CELL_HALF_H, spacing)]
        scored = [(float(x), y, cell_score(x, y)) for y in rows for x in columns]
        cells = [(x, y) for x, y, score in scored if score > _BADGE_CELL_DARK_MIN]
        total = sum(score for _, _, score in scored)
        key = (len(cells), total)
        if key > best_key:
            best_key = key
            best_cells = cells
    return sorted(best_cells, key=lambda c: (round(c[1] / 20), c[0]))


def bottom_row_centers(
    centers: list[tuple[float, float]],
    bottom_rows: int | None,
    gap: float = 20.0,
) -> list[tuple[float, float]]:
    """按 y 把数字牌聚成行，只保留最下面 ``bottom_rows`` 行。

    筛选列表每次滚动只上移约 0.7 行（不足一整行），新奇波总是从底部露出。
    因此每屏只扫最下面两排，就能在新行被移出可视区之前反复扫到它：既不漏扫，
    又不用每屏从头把所有行重点一遍。``bottom_rows=None`` 表示全扫（首屏）。
    相邻 y 差不超过 ``gap`` 视为同一行，避免相位抖动把一行拆成两组而漏扫。
    """
    if not centers or bottom_rows is None:
        return centers
    groups: list[list[float]] = []  # 每一行的 y 列表（按 y 递增）
    for _, y in sorted(centers, key=lambda c: c[1]):
        if groups and y - groups[-1][-1] <= gap:
            groups[-1].append(y)
        else:
            groups.append([y])
    bounds = [(g[0], g[-1]) for g in groups[-bottom_rows:]]
    return [c for c in centers if any(lo <= c[1] <= hi for lo, hi in bounds)]


def grid_settled(before: np.ndarray | None, after: np.ndarray | None) -> bool:
    """筛选清理：滚动动画是否已停稳（相邻两帧网格几乎一致）。"""
    if before is None or after is None:
        return False
    if before.shape != after.shape:
        return False
    diff = cv2.absdiff(before, after)
    mean = float(diff.mean())
    changed = int(np.count_nonzero(diff.max(axis=2) > 30))
    return mean < _GRID_STABLE_MEAN and changed < _GRID_STABLE_COUNT


def detect_evolve_dots(frame: np.ndarray | None) -> list[tuple[float, float]]:
    """奇波进化：检测网格卡片右上角的红色「可进化」圆点，返回基准坐标。

    实机校准：红点是高饱和小红圆（帧直径 14-15px、面积 70-110，H<12 或
    H>170、S>140、V>150）。直接点红点即可选中对应奇波并让详情出现进化图标
    （已实机验证）。只取网格区，避开详情面板与底部栏的红色元素。
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return []
    scale_x = frame.shape[1] / 800.0
    scale_y = frame.shape[0] / 450.0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    red = (((h < 12) | (h > 170)) & (s > 140) & (v > 150)).astype(np.uint8)
    rx1, ry1, rx2, ry2 = _EVO_DOT_ROI
    ax1, ay1 = int(rx1 * scale_x), int(ry1 * scale_y)
    ax2, ay2 = int(rx2 * scale_x), int(ry2 * scale_y)
    red[:ay1, :] = 0
    red[ay2:, :] = 0
    red[:, :ax1] = 0
    red[:, ax2:] = 0
    n, _, stats, cents = cv2.connectedComponentsWithStats(red, connectivity=8)
    dots: list[tuple[float, float]] = []
    for i in range(1, n):
        _x, _y, w, hgt, area = stats[i]
        if (
            _EVO_DOT_AREA_MIN <= area <= _EVO_DOT_AREA_MAX
            and _EVO_DOT_WHITE_MIN <= w <= _EVO_DOT_WHITE_MAX
            and _EVO_DOT_WHITE_MIN <= hgt <= _EVO_DOT_WHITE_MAX
        ):
            dots.append((float(cents[i][0] / scale_x), float(cents[i][1] / scale_y)))
    return sorted(dots, key=lambda d: (round(d[1] / 20), d[0]))


def evolve_icon_available(frame: np.ndarray | None) -> bool:
    """详情面板进化图标是否可进化：棕圆+青/黄闪电 => True；白火焰 => False。

    实机实测：可进化时青色(H75-105)≈123-179、黄色(H18-40)≈18-215 像素；
    二次进化图标信号更弱（cyan≈21/yellow≈7），不可进化/最终阶段青色仅 0-2。
    图标棕底自身可能贡献 yellow≈30+，所以必须用青色为主判据、黄色只作少量佐证，
    不能用两者合计（旧逻辑因此误点最终阶段奇波），也不能把黄色阈值设高
    （否则二次进化会被漏掉）。
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return False
    scale_x = frame.shape[1] / 800.0
    scale_y = frame.shape[0] / 450.0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    x1, y1, x2, y2 = _EVO_ICON_BOX
    ax1, ay1 = int(x1 * scale_x), int(y1 * scale_y)
    ax2, ay2 = int(x2 * scale_x), int(y2 * scale_y)
    hh, ss, vv = h[ay1:ay2, ax1:ax2], s[ay1:ay2, ax1:ax2], v[ay1:ay2, ax1:ax2]
    cyan = int(((hh >= 75) & (hh <= 105) & (ss > 100) & (vv > 120)).sum())
    yellow = int(((hh >= 18) & (hh <= 40) & (ss > 140) & (vv > 140)).sum())
    return cyan >= _EVO_ICON_CYAN_MIN and yellow >= _EVO_ICON_YELLOW_MIN


def evolution_animation_active(frame: np.ndarray | None) -> bool:
    """进化过场动画检测（颜色无关）。

    不同奇波的进化动画颜色各异（实见过满屏深绿、橙红等），不能用固定色相判断。
    共性：整屏被高饱和画面铺满；普通小屋/弹窗界面饱和度均值仅约 25-28，
    而进化动画约 134。故用全屏饱和度均值作为主判据，另保留高饱和橙红占比作为
    兼容特例（某些过场饱和度均值不高但橙红占比极高）。
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return False
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # 主判据：颜色无关的满屏高饱和。
    if float(s.mean()) > _EVO_ANIM_SAT_MEAN_MIN:
        return True
    # 兼容特例：高饱和橙红过场占比极高。
    orange = (h >= 3) & (h <= 30) & (s > 120) & (v > 110)
    return float(orange.mean()) > _EVO_ANIM_SAT_MIN


@dataclass(frozen=True)
class HutSlot:
    column: float
    row: float
    badge_y: float | None
    page: int | None  # 筛选列表没有页码，必须持续显示筛选状态。


class KiboHutLockTask(BaseGameTask):
    """从当前页扫到第 N 页锁定达标奇波；解锁需双重确认且保护奇特奇波。"""

    ensure_main_on_start = False
    ALLOW_UNLOCK = True  # 允许解锁，但仅在双重确认开启且奇波非奇特时执行。

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("奇波管理")
        # 奇波进化动画等待超时后置 True，阻止继续扫描/翻页（审查意见）。
        self._evo_aborted = False
        self._filter_type: str | None = None
        self._evo_run_stats = EvolveResult(0, 0, 0)
        self.description = self.tr(
            "管理奇波专用，不会放生奇波，现有三种工作模式：\n"
            "属性管理：根据自己设置的属性来锁定奇波，奇特奇波会强制上锁\n"
            "筛选清理：专门用于解锁没有闪光的异色/星彩奇波\n"
            "奇波进化：逐只核对下一形态，默认跳过需要材料的进化"
        )
        self.icon = Icons.Task

        # default_config 的 key 顺序即界面显示顺序：工作模式必须排最前，
        # 由它用 sub_configs 控制下面两组配置互斥显示。
        # 两类解锁开关/风险确认用不同 key，避免两种模式串台。
        self.default_config.update(
            {
                WORK_MODE_KEY: MODE_ATTR,
                **dict.fromkeys(STAT_KEYS, "关闭"),
                "扫描页数": 20,
                NAME_CONFIG_KEY: "",
                NEVER_UNLOCK_KEY: "",
                WEEKLY_BOSS_KEY: False,
                RARE_PRESET_KEY: False,
                "⚠️解锁未达标奇波": False,
                "⚠️我已了解解锁风险": False,
                FILTER_TYPE_KEY: "异色",
                FILTER_NAME_KEY: "",
                FILTER_UNLOCK_KEY: False,
                FILTER_CONFIRM_KEY: False,
                EVOLVE_ENABLE_KEY: False,
                EVOLVE_CONFIRM_KEY: False,
                EVOLVE_MATERIAL_KEY: False,
                "_识别等待(秒)": 0.35,
            }
        )
        # sub_configs 两层嵌套（框架递归 AND 判断）：
        #   工作模式 -> 该模式配置项 -> 解锁开关 -> 风险确认。
        # 筛选清理模式没有「扫描页数」：筛选结果靠底部判定自动下滑，无需填页数。
        attr_keys = [
            *STAT_KEYS,
            "扫描页数",
            NAME_CONFIG_KEY,
            NEVER_UNLOCK_KEY,
            WEEKLY_BOSS_KEY,
            RARE_PRESET_KEY,
            "⚠️解锁未达标奇波",
        ]
        clean_keys = [FILTER_TYPE_KEY, FILTER_NAME_KEY, FILTER_UNLOCK_KEY]
        evolve_keys = [EVOLVE_ENABLE_KEY]
        self.config_type.update(
            {
                WORK_MODE_KEY: {
                    "type": "drop_down",
                    "options": list(WORK_MODES),
                    "sub_configs": {
                        MODE_ATTR: attr_keys,
                        MODE_CLEAN: clean_keys,
                        MODE_EVOLVE: evolve_keys,
                    },
                },
                **{key: {"type": "drop_down", "options": list(GRADE_OPTIONS)} for key in STAT_KEYS},
                "扫描页数": {"min": 1, "max": 80, "step": 1},
                "_识别等待(秒)": {"min": 0.1, "max": 2.0, "step": 0.05},
                NAME_CONFIG_KEY: {"type": "line_edit"},
                NEVER_UNLOCK_KEY: {"type": "line_edit"},
                # 双重确认：只有开启了解锁开关，才显示"我已了解风险"确认开关。
                "⚠️解锁未达标奇波": {"sub_configs": {True: ["⚠️我已了解解锁风险"]}},
                FILTER_TYPE_KEY: {"type": "drop_down", "options": list(FILTER_TYPES)},
                FILTER_NAME_KEY: {"type": "line_edit"},
                FILTER_UNLOCK_KEY: {"sub_configs": {True: [FILTER_CONFIRM_KEY]}},
                EVOLVE_ENABLE_KEY: {"sub_configs": {True: [EVOLVE_CONFIRM_KEY]}},
                EVOLVE_CONFIRM_KEY: {"sub_configs": {True: [EVOLVE_MATERIAL_KEY]}},
            }
        )
        # 描述保持简短：窄窗口下左侧文字栏会被固定宽度的控件挤窄，长描述会竖排。
        # 详细规则见任务顶部说明，不在配置项描述里展开。
        self.config_description.update(
            {
                WORK_MODE_KEY: self.tr("可根据需求选择不同工作模式。"),
                **{key: self.tr("达到就锁定。") for key in STAT_KEYS},
                "扫描页数": self.tr("从当前页扫到该页，最多 80 页。"),
                "_识别等待(秒)": self.tr("点击后等待详情刷新的秒数。"),
                NAME_CONFIG_KEY: self.tr("名字逗号分隔，扫到即上锁。"),
                NEVER_UNLOCK_KEY: self.tr("永不解锁名单，逗号分隔。"),
                WEEKLY_BOSS_KEY: self.tr("上锁阿玛尔蒂亚、柯瑞夏。"),
                RARE_PRESET_KEY: self.tr("上锁绒心布里尼、星云伊欧。"),
                "⚠️解锁未达标奇波": self.tr("危险：解锁未达标的普通奇波！"),
                "⚠️我已了解解锁风险": self.tr(
                    "二次确认：我已知晓解锁属性未达标的奇波的风险，需同时开启才可正常使用解锁功能"
                ),
                FILTER_TYPE_KEY: self.tr("选择要清理的特殊类型。"),
                FILTER_NAME_KEY: self.tr("名单内奇波强制上锁（即使单独异色/星彩），逗号分隔。"),
                FILTER_UNLOCK_KEY: self.tr("危险：解锁单独异色/星彩，自动上锁闪光！"),
                FILTER_CONFIRM_KEY: self.tr("我已了解此操作会解锁单独异色或星彩奇波，并为闪光和保护名单内的奇波上锁。"),
                EVOLVE_ENABLE_KEY: self.tr("危险！仅进化能核对下一形态的奇波，进化不可逆。"),
                EVOLVE_MATERIAL_KEY: self.tr("默认跳过消耗材料的进化。开启后允许按游戏表中的数量消耗专属材料。"),
                EVOLVE_CONFIRM_KEY: self.tr(
                    "我已知晓进化可能会导致想要培养的奇波提前进化，进化不可逆，需同时开启才可正常使用"
                ),
            }
        )

    def _box(self, coords: tuple[int, int, int, int]):
        x1, y1, x2, y2 = coords
        return self.box_of_screen(x1 / 800, y1 / 450, x2 / 800, y2 / 450)

    def _ocr_match(self, key: str):
        return self.lang.kibo_hut.matchers_for_all_locales(_OCR_LANG_KEYS[key])

    def _matches(self, key: str, text: str, *, full: bool = False) -> bool:
        text = text.strip()
        return any(
            (m.fullmatch(text) if full else m.search(text)) if isinstance(m, re.Pattern) else m == text
            for m in self.lang.kibo_hut.matchers_for_all_locales(key)
        )

    def _read_grade_info(self, frame) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
        """每项只识别一次。保留可读的等级，允许单项达标时上锁。"""
        grades: dict[str, str] = {}
        details: dict[str, tuple[str, str]] = {}
        scale = frame.shape[1] / 800
        boxes = [self._box(coords) for coords in _GRADE_BOXES.values()]
        results = self.ocr_batch(boxes, frame=frame)
        for stat, box, result in zip(_GRADE_BOXES, boxes, results, strict=True):
            text = result.name if result else ""
            grade, raw = grade_from_pixels(text, box.crop_frame(frame), scale)
            if grade:
                grades[stat] = grade
                details[stat] = (grade, raw)
        return grades, details

    def _read_grades(self, frame) -> dict[str, str] | None:
        """只取等级字典，供启动检测等场景使用。"""
        grades, _details = self._read_grade_info(frame)
        return grades if len(grades) == len(STAT_KEYS) else None

    def _page_text(self, frame) -> str:
        """读取标题行文本。det=False（单行）避免把锁定图标单独识别成数字。"""
        boxes = self.ocr(box=self._box(_PAGE_BOX), frame=frame, det=False)
        return "".join(box.name for box in boxes)

    def _read_page(self, frame) -> int | None:
        if frame is None or self.is_loading_screen(frame):
            return None
        text = self._page_text(frame)
        page = parse_page(text)
        if page is None:
            return None
        # 任意两位数字也可能是体力、邮件或活动计数。改过小屋名时用底栏独立核验。
        if self._matches("hut_controls", text):
            return page
        footer = self.ocr(frame=frame, y=0.85, det=True)
        return page if any(self._matches("hut_controls", item.name) for item in footer) else None

    def _read_name(self, frame) -> str:
        """读取详情面板顶部的奇波名字（det=False 单行识别）。"""
        boxes = self.ocr(box=self._box(_NAME_BOX), frame=frame, det=False)
        return "".join(box.name for box in boxes)

    def _is_in_hut(self, frame) -> bool:
        return self._read_page(frame) is not None

    def _hut_entry_visible(self, frame) -> bool:
        """仅在游戏主界面且入口区域有内容时尝试进入。"""
        if frame is None or self.is_loading_screen(frame):
            return False
        crop = self._box(_HUT_ICON_BOX).crop_frame(frame)
        if crop is None or crop.size == 0:
            return False
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return int(np.ptp(gray)) >= 20 and self._ui_page_appear_in_frame(page_main, frame)

    def _try_enter_hut(self) -> bool:
        next_input = 0.0
        via_icon = False
        poll = OcrPoll()
        frames = iter(self.loop(14, raise_if_time_out=False))
        for frame in frames:
            if frame is None or self.is_loading_screen(frame) or not poll.due(self.active_time()):
                continue
            if self._is_in_hut(frame):
                self.log_info(self.tr("已进入奇波小屋。"))
                return True
            if self.active_time() < next_input or not self._hut_entry_visible(frame):
                continue
            if not via_icon:
                self.send_key("p", down_time=0.09)
            else:
                with hold_key(self, "alt") as device:
                    if device is not None:
                        # 按 P 后可能恰在 Alt 按住期间完成跳转。点击前丢弃旧帧。
                        fresh = next(frames, None)
                        if fresh is not None and not self.is_loading_screen(fresh):
                            if self._is_in_hut(fresh):
                                return True
                            if self.executor.interaction is device and self._hut_entry_visible(fresh):
                                x, y = _HUT_ICON_CLICK
                                self.click_relative(x / 800, y / 450)
            via_icon = not via_icon
            poll.reset()
            next_input = self.active_time() + 1.5
        return False

    def _is_locked(self, frame) -> bool | None:
        return lock_state(self._box(_LOCK_BOX).crop_frame(frame))

    def _set_locked(self, target: bool, guard: Callable[[np.ndarray], bool | None]) -> bool:
        """每帧复核同一格和保护条件。守卫返回 None 时仅允许在已点击后继续取帧。"""
        if not target and not self.ALLOW_UNLOCK:
            return False
        sent = False
        next_click = 0.0
        poll = OcrPoll()
        for frame in self.loop(5, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                continue
            now = self.active_time()
            if not poll.due(now):
                continue
            allowed = guard(frame)
            if allowed is None and sent:
                continue
            if not allowed:
                return False
            state = self._is_locked(frame)
            if state is None:
                continue
            if state == target:
                return sent
            if now >= next_click:
                x, y = _LOCK_CLICK
                accepted = self.click_relative(x / 800, y / 450)
                sent |= accepted is not False
                poll.reset()
                next_click = self.active_time() + 1.0
        self.log_warning(self.tr("未能确认当前奇波的锁定状态，请手动核对。"))
        return False

    def _is_rare(self, frame) -> bool | None:
        return is_rare_from_pixels(self._box(_RARE_ICON_BOX).crop_frame(frame))

    @staticmethod
    def _badge_pixels(frame, slot: HutSlot):
        if slot.badge_y is None:
            return None
        return frame[_badge_region(frame, slot.column, slot.badge_y)]

    def _slot_present(self, frame, slot: HutSlot) -> bool:
        """页面和卡片均需来自当前帧。属性页的等级牌在固定格下沿。"""
        if slot.page is None:
            if not self._filter_type or not self._filter_active(frame):
                return False
        elif self._read_page(frame) != slot.page:
            return False
        if slot.badge_y is not None:
            # 只复查刚定位的数字牌，不能因其他行的相位变化而误认同名邻格。
            return slot_has_number_badge(self._badge_pixels(frame, slot), tight=True)
        x, y = int(slot.column), int(slot.row)
        pixels = self._box((x - 20, y + 8, x + 30, y + 40)).crop_frame(frame)
        return slot_has_number_badge(pixels)

    def _selected(self, frame, slot: HutSlot) -> bool:
        return self._slot_present(frame, slot) and self._card_selected(frame, slot.column, slot.row, slot.badge_y)

    def _click_slot_until_selected(self, slot: HutSlot, settle: float) -> np.ndarray | None:
        """一旦来源消失就丢弃本格，已经选中时直接验证详情稳定性。"""
        offsets = (0, 6, -6, 12, -12, 18, -18, 24)
        next_click = 0.0
        attempt = 0
        selected_since = None
        poll = OcrPoll(0.15)
        for frame in self.loop(max(6.0, settle * 4), raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                selected_since = None
                continue
            now = self.active_time()
            if not poll.due(now):
                continue
            if not self._slot_present(frame, slot):
                return None
            if self._card_selected(frame, slot.column, slot.row, slot.badge_y):
                if selected_since is None:
                    selected_since = now
                elif now - selected_since >= settle:
                    return frame
                continue
            selected_since = None
            if now < next_click:
                continue
            dy = offsets[attempt % len(offsets)] if slot.badge_y is not None else 0
            y = max(_BADGE_DETECT_ROI[1], min(slot.row + dy, _BADGE_DETECT_ROI[3] - 1))
            self.click_relative(slot.column / 800, y / 450)
            poll.reset()
            attempt += 1
            next_click = self.active_time() + max(settle, 0.45)
        return None

    def _wait_detail(self, slot: HutSlot, settle: float):
        frame = self._click_slot_until_selected(slot, settle)
        if frame is None:
            return None
        grades, details = self._read_grade_info(frame)
        return frame, grades, details

    def _scan_slot(
        self,
        column: int,
        row: int,
        requirement: dict[str, str],
        settle: float,
        unlock_enabled: bool = False,
        name_targets: list[str] | None = None,
        never_unlock_targets: list[str] | None = None,
        *,
        page: int,
    ) -> str:
        slot = HutSlot(column, row, None, page)
        result = self._wait_detail(slot, settle)
        if result is None:
            self.log_info(f"奇波[{column},{row}] 详情读取失败，跳过。")
            return SLOT_UNCHANGED
        frame, grades, details = result
        self.log_info(f"奇波[{column},{row}] 判定等级={details}")

        def decide(rare: bool | None, values, name: str) -> bool | None:
            if rare or name_matches(name, name_targets or []):
                return True
            if not values:
                return None
            if matches_requirement(values, requirement):
                return True
            # 上锁只需一项达标，解锁必须在当前帧读全六项，写入前也要复核。
            if (
                len(values) != len(STAT_KEYS)
                or rare is None
                or not unlock_enabled
                or not normalize_name(name)
                or name_matches(name, never_unlock_targets or [])
            ):
                return None
            if any(self._strip_prefix(name, key)[0] for key in ("flash", "shiny", "star_color")):
                return None
            return False

        name = self._read_name(frame)
        if not normalize_name(name) and (name_targets or never_unlock_targets or unlock_enabled):
            poll = OcrPoll()
            for fresh in self.loop(1.5, raise_if_time_out=False):
                if fresh is None or self.is_loading_screen(fresh) or not poll.due(self.active_time()):
                    continue
                if not self._selected(fresh, slot):
                    return SLOT_UNCHANGED
                frame = fresh
                name = self._read_name(frame)
                grades, _ = self._read_grade_info(frame)
                if normalize_name(name) or self._is_rare(frame):
                    break
        target = decide(self._is_rare(frame), grades, name)
        if target is None:
            return SLOT_UNCHANGED

        def same_target(current) -> bool | None:
            if not self._selected(current, slot):
                return False
            current_name = self._read_name(current)
            if normalize_name(name) != normalize_name(current_name):
                return False
            # 解锁动画可能短暂遮住奇特标记。等标记恢复后再复核六项和锁态。
            rare = self._is_rare(current)
            if not target and rare is None:
                return None
            values, _ = self._read_grade_info(current)
            return decide(rare, values, current_name) == target

        changed = self._set_locked(target, same_target)
        return slot_action(changed, SLOT_LOCKED if target else SLOT_UNLOCKED)

    def _goto_next_page(self, target: int, *, via_arrow: bool = False) -> bool:
        """调用方持有已扫描页码，输入前后均只接受该页或相邻的目标页。"""
        if not 2 <= target <= _PAGE_MAX:
            return False
        next_press = 0.0
        poll = OcrPoll()
        for frame in self.loop(8, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame) or not poll.due(self.active_time()):
                continue
            page = self._read_page(frame)
            if page is None:
                continue
            if page == target:
                return True
            if page != target - 1:
                return False
            if self.active_time() < next_press:
                continue
            if via_arrow:
                x, y = _EVO_NEXT_PAGE_CLICK
                self.click_relative(x / 800, y / 450)
            else:
                self.send_key("d", down_time=0.09)
            poll.reset()
            next_press = self.active_time() + 2.5
        return False

    # ── 筛选清理模式：通过游戏内筛选面板，解锁单独异色/星彩，保留闪光 ──
    def _is_flash(self, frame) -> bool | None:
        """首位图标：True=闪光，False=确认无闪光，None=识别不确定。"""
        return flash_state_from_pixels(self._box(_FLASH_BOX).crop_frame(frame))

    def _type_button_pixels(self, frame, box):
        """裁剪类型按钮 OCR box 并向四周扩展，覆盖按钮深色背景带。

        返回 ``None`` 表示裁剪越界/空图。OCR box 是实际帧像素坐标，pad 需按
        基准 800 宽换算到实际帧宽，保证 1920x1080 下扩展量一致。
        """
        if frame is None:
            return None
        pad = max(2, round(_FILTER_BTN_PAD * frame.shape[1] / 800))
        x1 = max(0, box.x - pad)
        y1 = max(0, box.y - pad)
        x2 = min(frame.shape[1], box.x + box.width + pad)
        y2 = min(frame.shape[0], box.y + box.height + pad)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    def _filter_active(self, frame) -> bool:
        if frame is None or self.is_loading_screen(frame):
            return False
        return bool(
            self.ocr(box=self._box((30, 400, 140, 432)), frame=frame, match=self._ocr_match("筛选中"), det=True)
        )

    def _panel_buttons(self, frame) -> dict:
        """每帧只读一次面板。重复文字、同一个框命中多类均不能作为按钮。"""
        hits = {}
        for box in self.ocr(box=self._box(_PANEL_BOX), frame=frame, det=True):
            # 右侧详情栏也落在面板区域，不能把“星彩水灵仔”中的前缀当作“星彩”按钮。
            keys = [
                key
                for key in ("所有小屋", *_FILTER_TYPE_BUTTONS, "确认")
                if self._matches(_OCR_LANG_KEYS[key], box.name, full=True)
            ]
            if self._matches("filter_heading", box.name, full=True):
                hits["heading"] = box
            if len(keys) == 1:
                key = keys[0]
                hits[key] = box if key not in hits else None
        return hits

    def _button_state(self, frame, box) -> bool | None:
        if box is None or box.width <= 0 or box.height <= 0:
            return None
        pixels = self._type_button_pixels(frame, box)
        if pixels is None:
            return None
        return filter_type_selected_from_pixels(pixels)

    def _apply_filter(self, type_name: str) -> bool:
        """范围回读后才能滚动到类型。确认只使用当前帧核验过的按钮。"""
        next_input = 0.0
        opening = scope_ok = opened = submitted = False
        poll = OcrPoll()
        for frame in self.loop(35, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame) or not poll.due(self.active_time()):
                continue
            buttons = self._panel_buttons(frame)
            confirm = buttons.get("确认")
            panel = bool(
                buttons.get("heading")
                or buttons.get("所有小屋")
                or any(buttons.get(key) for key in _FILTER_TYPE_BUTTONS)
            )
            active = self._filter_active(frame)
            if not panel and not confirm and active:
                # 不能借用已存在的筛选状态或在旧面板下面可见的状态文字。
                return submitted
            if self.active_time() < next_input:
                continue
            if not panel:
                if not opened and not confirm and self._is_in_hut(frame):
                    x, y = _FUNNEL_CLICK
                    if self.click_relative(x / 800, y / 450) is not False:
                        opening = True
                    next_input = self.active_time() + 0.8
                continue
            if not opening:
                return False
            if not confirm:
                continue
            opened = True
            scope = self._button_state(frame, buttons.get("所有小屋"))
            if scope is not None:
                scope_ok = scope
            if not scope_ok:
                if submitted:
                    return False
                if scope is False:
                    self.click(buttons["所有小屋"])
                else:
                    self.scroll_relative(_PANEL_SCROLL[0] / 800, _PANEL_SCROLL[1] / 450, 3)
            else:
                states = {key: self._button_state(frame, buttons.get(key)) for key in _FILTER_TYPE_BUTTONS}
                if all(value is None for value in states.values()):
                    if submitted:
                        return False
                    self.scroll_relative(_PANEL_SCROLL[0] / 800, _PANEL_SCROLL[1] / 450, -3)
                elif None in states.values():
                    # 只识别出部分类型，不能把漏检的按钮当成未选中。
                    continue
                elif all(value == (key == type_name) for key, value in states.items()):
                    if self.click(confirm) is not False:
                        submitted = True
                elif submitted:
                    return False
                else:
                    # 先清除其余已选项，再补选目标。下一帧重新读取所有按钮。
                    key = next((k for k, v in states.items() if v and k != type_name), type_name)
                    self.click(buttons[key])
            next_input = self.active_time() + (1.2 if submitted else 0.55)
        return False

    def _close_filter(self) -> bool:
        """仅从已识别的筛选结果或筛选面板退出，不在未知画面发送返回键。"""
        next_input = 0.0
        poll = OcrPoll()
        for frame in self.loop(6, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame) or not poll.due(self.active_time()):
                continue
            buttons = self._panel_buttons(frame)
            panel = buttons.get("确认") and any(buttons.get(k) for k in ("heading", "所有小屋", *_FILTER_TYPE_BUTTONS))
            active = self._filter_active(frame)
            if not panel and not active and self._is_in_hut(frame):
                return True
            if self.active_time() < next_input:
                continue
            if panel:
                self.click_relative(_BACK_CLICK[0] / 800, _BACK_CLICK[1] / 450)
            elif active:
                self.send_key("esc", down_time=0.09)
            else:
                continue
            next_input = self.active_time() + 0.8
        return False

    def _grid_frame(self, frame):
        return self._box(_GRID_ROI).crop_frame(frame).copy()

    def _stable_grid(self, *, filtered: bool):
        previous = None
        poll = OcrPoll(0.15)
        for frame in self.loop(4, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            if not poll.due(self.active_time()):
                continue
            if not (self._filter_active(frame) if filtered else self._is_in_hut(frame)):
                previous = None
                continue
            grid = self._grid_frame(frame)
            if grid_settled(previous, grid):
                return frame
            previous = grid
        return None

    def _scroll_grid(self) -> bool:
        """比较滚轮发送前后的同一网格。不能把点击卡片造成的帧差算作滚动。"""
        before = previous = None
        next_input = 0.0
        moved = False
        poll = OcrPoll(0.15)
        for frame in self.loop(5, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                previous = None
                continue
            if not poll.due(self.active_time()):
                continue
            if not self._filter_active(frame):
                return False
            current = self._grid_frame(frame)
            if before is not None and grid_changed(before, current):
                moved = True
            if grid_settled(previous, current):
                if moved:
                    return True
                if self.active_time() >= next_input:
                    before = current
                    self.scroll_relative((_GRID_ROI[0] + 200) / 800, (_GRID_ROI[1] + 200) / 450, -3)
                    next_input = self.active_time() + 1.2
            previous = current
        return False

    def _read_detail_name(self, frame) -> str:
        return self._read_name(frame) if frame is not None else ""

    def _strip_prefix(self, name: str, key: str) -> tuple[str, str]:
        for matcher in self.lang.kibo_hut.matchers_for_all_locales(key):
            if isinstance(matcher, re.Pattern):
                if match := matcher.match(name):
                    return match.group(), name[match.end() :].lstrip()
            elif name.startswith(matcher):
                return matcher, name[len(matcher) :].lstrip()
        return "", name

    def _card_selected(self, frame, column: float, row: float, badge_y: float | None = None) -> bool:
        """判断指定卡片是否出现选中高亮（实时帧，不依赖详情名字）。"""
        by = badge_y if badge_y is not None else row + _BADGE_CLICK_UP
        x1, x2 = column - _SELECT_CARD_HALF_W, column + _SELECT_CARD_HALF_W
        y1, y2 = by - _SELECT_CARD_TOP, by - _SELECT_CARD_BOTTOM
        # 先把 ROI 钳制在 800x450 基准画面内。数字牌中心允许 y=40-49，
        # badge_y=46 时 y1=-4；ok-script 的 crop_frame 会原样把负坐标换算成
        # 负切片（1920x1080 下 -10:98），得到空图后 OpenCV 断言会中止整个扫描。
        # 审查意见：先限制裁剪边界，再检查裁剪结果是否为空。
        x1, x2 = max(0.0, min(800.0, x1)), max(0.0, min(800.0, x2))
        y1, y2 = max(0.0, min(450.0, y1)), max(0.0, min(450.0, y2))
        if x2 <= x1 or y2 <= y1 or frame is None:
            return False
        # _box 的基准坐标是整数像素；数字牌中心经 DFT 子像素拟合后带小数，
        # 这里取整以免 ty 报 float/int 不匹配（对像素 ROI 无精度损失）。
        pixels = self._box((int(x1), int(y1), int(x2), int(y2))).crop_frame(frame)
        if pixels is None or getattr(pixels, "size", 0) == 0:
            return False
        return selected_card_from_pixels(pixels)

    def _clean_target(self, frame, name: str, protected: list[str]) -> bool | None:
        if name_matches(name, protected):
            return True
        flash = self._is_flash(frame)
        if flash is not False:
            return flash
        # 状态栏只有通用的「筛选中」。用本格的类型前缀独立核对，改名或漏识别时不解锁。
        if self._filter_type not in FILTER_TYPES[:2]:
            return None
        prefix, species = self._strip_prefix(name.strip(), _OCR_LANG_KEYS[self._filter_type])
        if not prefix or not normalize_name(species) or self._strip_prefix(species, "flash")[0]:
            return None
        return False

    def _clean_card(self, slot: HutSlot, frame, protected_names: list[str]) -> bool:
        name = self._read_detail_name(frame)
        target = self._clean_target(frame, name, protected_names)
        if target is None:
            return False

        def same_target(current) -> bool:
            if not self._selected(current, slot):
                return False
            new_name = self._read_detail_name(current)
            if normalize_name(name) != normalize_name(new_name):
                return False
            return self._clean_target(current, new_name, protected_names) == target

        changed = self._set_locked(target, same_target)
        if changed:
            self.log_info(
                self.tr("奇波[{column},{row}] {name} {kind} -> {action}").format(
                    column=round(slot.column),
                    row=round(slot.row),
                    name=name,
                    kind=self.tr("闪光") if self._is_flash(frame) else self.tr("单独"),
                    action=self.tr("锁定") if target else self.tr("解锁"),
                )
            )
        elif target and self._is_locked(frame) is not True and name_matches(name, protected_names):
            self.log_info(
                self.tr("奇波[{column},{row}] {name} 在名字保护名单中，但无法确认已上锁。").format(
                    column=round(slot.column), row=round(slot.row), name=name
                )
            )
        return changed

    def _scan_clean_screen(
        self,
        settle: float,
        scan_rows: int | None = None,
        stats: dict | None = None,
        protected_names: list[str] | None = None,
    ) -> int:
        screen = self._stable_grid(filtered=True)
        centers = detect_badge_centers(screen)
        changed = clicked = 0
        for column, badge_y in bottom_row_centers(centers, scan_rows):
            slot = HutSlot(column, badge_y - _BADGE_CLICK_UP, badge_y, None)
            frame = self._click_slot_until_selected(slot, settle)
            if frame is None:
                # 来源可能已切换。绝不把本屏剩余坐标用于新页面。
                break
            clicked += 1
            if self._clean_card(slot, frame, protected_names or []):
                changed += 1
        if stats is not None:
            stats.update(detected=len(centers), clicked=clicked)
        return changed

    def _clean_type(self, type_name: str, settle: float, protected_names: list[str] | None = None) -> int:
        if type_name not in FILTER_TYPES[:2]:
            return 0
        self.log_info(self.tr("开始清理类型：{name}").format(name=type_name))
        if not self._apply_filter(type_name):
            self.log_info(self.tr("未能确认筛选类型为 {name}，跳过该类型以避免误解锁。").format(name=type_name))
            return 0
        self._filter_type = type_name
        total = 0
        try:
            for screen in range(120):
                stats = {}
                total += self._scan_clean_screen(settle, None if screen == 0 else 2, stats, protected_names)
                if not stats["clicked"] or not self._scroll_grid():
                    break
        finally:
            self._filter_type = None
        return total

    def _run_clean(self) -> None:
        """筛选清理模式：双重确认 -> 进小屋 -> 逐类型清理。"""
        if not (self.config_int(FILTER_UNLOCK_KEY, 0) and self.config_int(FILTER_CONFIRM_KEY, 0)):
            self.log_info(self.tr("请先开启「解锁单独异色/星彩」并勾选风险确认后再运行。"))
            return
        self.log_info(self.tr("【警告】将解锁单独异色/星彩，并自动上锁闪光异色/星彩！"))
        filter_type = self.config_str(FILTER_TYPE_KEY, "异色")
        types = ("异色", "星彩") if filter_type == BOTH_TYPES else (filter_type,)
        settle = self.config_float("_识别等待(秒)", 0.35)
        # 名字保护名单：命中的奇波强制上锁（即使是单独异色/星彩，原本解锁的也锁上）。
        protected_names = parse_name_targets(self.config_str(FILTER_NAME_KEY, ""))
        self.log_info(self.tr("奇波筛选清理 类型={types}").format(types=types))
        if protected_names:
            self.log_info(self.tr("名字保护名单：{names}").format(names="、".join(protected_names)))
        if not self._try_enter_hut():
            raise WaitFailedException(self.tr("未能进入奇波小屋界面，请手动打开该界面后重试。"))
        total = 0
        for type_name in types:
            total += self._clean_type(type_name, settle, protected_names)
            if not self._close_filter():
                self.log_info(self.tr("未能确认返回小屋，停止清理。"))
                break
        self.info_set(self.tr("已处理奇波"), str(total))

    # ── 奇波进化模式 ──
    def _evo_confirm_dialog(self, slot: HutSlot, name: str) -> bool:
        """只接受从当前小屋、当前卡片进入的弹窗。已发出的确认不重放。"""
        opened = False
        next_input = next_check = next_confirm = 0.0
        poll = OcrPoll()
        for frame in self.loop(8, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                continue
            action = self.confirm_dialog_action(frame)
            if action is not None:
                if not poll.due(self.active_time()):
                    continue
                if not opened or self._read_detail_name(frame) != name:
                    return False
                # 蒙层会压暗底图。用原格数字牌的白字校正亮度，再核对页码、数字牌及选中高亮。
                # 原格被完全挡住时不能区分同名个体，停止提交。
                badge = self._badge_pixels(frame, slot)
                background = frame
                if badge is not None and badge.size:
                    white = float(np.percentile(badge, 99))
                    if 80 <= white < 210:
                        background = cv2.convertScaleAbs(frame, alpha=240 / white)
                if not self._selected(background, slot):
                    return False
                if action == "ambiguous":
                    continue
                now = self.active_time()
                if action == "checkbox":
                    if now >= next_check:
                        self.handle_confirm(frame)
                        poll.reset()
                        next_check = now + 0.5
                elif now >= next_confirm:
                    if self.handle_confirm(frame):
                        return True
                    next_confirm = now + 0.6
                continue
            if self.active_time() < next_input or not self._selected(frame, slot):
                continue
            if self._read_detail_name(frame) != name or not evolve_icon_available(frame):
                return False
            ix, iy = _EVO_ICON_CLICK
            if self.click_relative(ix / 800, iy / 450) is not False:
                opened = True
            next_input = self.active_time() + 1.2
        return False

    def _evo_wait_animation(self, slot: HutSlot, expected: str, settle: float) -> bool:
        """结果页消失后，连续新帧确认原位置仍然选中且名称恰好变成下一形态。"""
        seen_anim = False
        restored_since = None
        next_click = 0.0
        poll = OcrPoll()
        for frame in self.loop(30, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame):
                restored_since = None
                continue
            animating = evolution_animation_active(frame)
            seen_anim |= animating
            if not seen_anim or not poll.due(self.active_time()):
                continue
            prompts = [
                box
                for box in self.ocr(frame=frame, x=0.2, y=0.84, to_x=0.8, det=True)
                if self._matches("click_continue", box.name) or self._matches("click_end", box.name)
            ]
            if prompts:
                restored_since = None
                if len(prompts) == 1 and self.active_time() >= next_click:
                    self.click(prompts[0])
                    next_click = self.active_time() + max(0.45, settle)
                continue
            if animating or not self._selected(frame, slot):
                restored_since = None
                continue
            if normalize_name(self._read_detail_name(frame)) != normalize_name(expected):
                restored_since = None
                continue
            if restored_since is None:
                restored_since = self.active_time()
            elif self.active_time() - restored_since >= settle:
                return True
        return False

    def _evolution_step(self, name: str) -> tuple[str, Evolution] | None:
        # 精确匹配客户端名称。昵称、未收录语言和跨服歧义均不可用模糊匹配进化。
        species = name
        for key in ("flash", "shiny", "star_color"):
            _, species = self._strip_prefix(species, key)
        step = evolution_for(species)
        if step is None:
            return None
        if step.material and not self.config_int(EVOLVE_MATERIAL_KEY, 0):
            self.log_info(
                self.tr("跳过 {name} 的进化，需要 {item} × {count}。").format(
                    name=name, item=step.material, count=step.amount
                )
            )
            return None
        return name[: -len(species)] + step.next_name, step

    def _evo_bump(self, *, confirmed: int = 0, requested: int = 0, unknown: int = 0) -> None:
        total = self._evo_run_stats
        self._evo_run_stats = EvolveResult(int(total) + confirmed, total.requested + requested, total.unknown + unknown)

    def _evolve_detail(self, slot: HutSlot, name: str, settle: float) -> EvolveResult:
        confirmed = requested = 0
        seen = set()
        while (transition := self._evolution_step(name)) is not None:
            expected, step = transition
            if step.pet_id in seen:
                break
            seen.add(step.pet_id)
            if not self._evo_confirm_dialog(slot, name):
                # 可能是弹窗仍然覆盖小屋。没有明确回到原页面前不得继续点击下一格。
                self._evo_aborted = True
                self.log_info(self.tr("未能核实进化确认框，停止扫描。"))
                break
            requested += 1
            # 先登记在途和待核对，再进行任何可中断的 OCR、取帧或等待。
            self._evo_bump(requested=1, unknown=1)
            self._evo_aborted = True
            pending = self.tr("第 {page} 页 [{x},{y}] {name} → {expected}").format(
                page=slot.page, x=round(slot.column), y=round(slot.row), name=name, expected=expected
            )
            if step.material:
                pending += f" ({step.material} × {step.amount})"
            self.info_set(self.tr("待核对进化"), pending)
            self.log_info(self.tr("待核对进化") + " " + pending)
            if not self._evo_wait_animation(slot, expected, settle):
                self.log_info(self.tr("未核实进化结果，已记录待核对的奇波并停止进化。"))
                break
            self._evo_bump(confirmed=1, unknown=-1)
            self._evo_aborted = False
            self.info_set(self.tr("待核对进化"), "")
            confirmed += 1
            name = expected
            # 二次进化必须是本次已核实的下一阶段，且当前图标仍可用。
            if not (next_step := evolution_for(step.next_name)) or next_step.pet_id != step.next_id:
                break
            for frame in self.loop(3, raise_if_time_out=False):
                if frame is None or self.is_loading_screen(frame):
                    continue
                actual = self._read_detail_name(frame)
                if not self._selected(frame, slot) or normalize_name(actual) != normalize_name(name):
                    self._evo_aborted = True
                    break
                name = actual
                if not evolve_icon_available(frame):
                    return EvolveResult(confirmed, requested, 0)
                break
            else:
                self._evo_aborted = True
            if self._evo_aborted:
                break
        return EvolveResult(confirmed, requested, requested - confirmed)

    def _scan_evolve_screen(self, screen, page: int, settle: float) -> int:
        centers = detect_badge_centers(screen, paged=True)
        self.log_info(self.tr("本页检测到 {count} 个奇波，逐个检查进化图标。").format(count=len(centers)))
        confirmed = 0
        for column, badge_y in centers:
            slot = HutSlot(column, badge_y - _BADGE_CLICK_UP, badge_y, page)
            frame = self._click_slot_until_selected(slot, settle)
            if frame is None:
                self._evo_aborted = True
                break
            if not evolve_icon_available(frame):
                continue
            name = self._read_detail_name(frame)
            if not name:
                continue
            confirmed += self._evolve_detail(slot, name, settle)
            if self._evo_aborted:
                break
        return confirmed

    def _run_evolve(self) -> None:
        if not (self.config_int(EVOLVE_ENABLE_KEY, 0) and self.config_int(EVOLVE_CONFIRM_KEY, 0)):
            self.log_info(self.tr("请先开启「执行奇波进化」并勾选进化不可逆风险确认后再运行。"))
            return
        self.log_info(self.tr("【警告】奇波进化不可逆！无法核对下一形态或未授权消耗材料时会跳过。"))
        if not self._try_enter_hut():
            raise WaitFailedException(self.tr("未能进入奇波小屋界面，请手动打开该界面后重试。"))
        settle = self.config_float("_识别等待(秒)", 0.35)
        self._evo_run_stats = EvolveResult(0, 0, 0)
        self._evo_aborted = False
        expected_page = None
        try:
            for _ in range(_PAGE_MAX):
                screen = self._stable_grid(filtered=False)
                page = self._read_page(screen) if screen is not None else None
                if page is None or (expected_page is not None and page != expected_page):
                    self.log_info(self.tr("翻页后未读到页码，扫描未完成，停止翻页。"))
                    break
                count = self._scan_evolve_screen(screen, page, settle)
                self.log_info(self.tr("第 {page} 页已证实完成 {count} 次进化。").format(page=page, count=count))
                if self._evo_aborted or page == _PAGE_MAX:
                    break
                expected_page = page + 1
                if not self._goto_next_page(expected_page, via_arrow=True):
                    self.log_info(self.tr("未能从第 {page} 页翻到下一页，提前结束扫描。").format(page=page))
                    break
        finally:
            total = self._evo_run_stats
            self.log_info(
                self.tr("进化结束：已请求 {requested} 次，已证实完成 {confirmed} 次，结果未知 {unknown} 次。").format(
                    requested=total.requested, confirmed=int(total), unknown=total.unknown
                )
            )
            self.info_set(self.tr("已进化次数"), str(int(total)))
            self.info_set(self.tr("结果未知次数"), str(total.unknown))

    def run(self) -> None:
        mode = self.config_str(WORK_MODE_KEY, MODE_ATTR)
        if mode == MODE_CLEAN:
            self._run_clean()
            return
        if mode == MODE_EVOLVE:
            self._run_evolve()
            return
        self._run_attr_lock()

    def _run_attr_lock(self) -> None:
        requirement = {key: self.config_str(key, "关闭") for key in STAT_KEYS}
        # 名字目标：用户填的名字 + 周本预设 + 珍迹预设。
        name_targets = parse_name_targets(self.config_str(NAME_CONFIG_KEY, ""))
        # 永不解锁名单：用户手动锁定/想保留的奇波填这里。画面无法区分锁定来源，
        # 这是显式可验证的保护规则，解锁前逐只核对（审查意见）。
        never_unlock_targets = parse_name_targets(self.config_str(NEVER_UNLOCK_KEY, ""))
        if self.config_int(WEEKLY_BOSS_KEY, 0):
            name_targets.extend(normalize_name(n) for n in WEEKLY_BOSS_NAMES)
        if self.config_int(RARE_PRESET_KEY, 0):
            name_targets.extend(normalize_name(n) for n in RARE_PRESET_NAMES)
        if not any(value != "关闭" for value in requirement.values()) and not name_targets:
            self.log_info(self.tr("请至少设置一项属性等级或要上锁的名字。"))
            return
        max_page = self.config_int("扫描页数", 20)
        settle = self.config_float("_识别等待(秒)", 0.35)
        # 解锁需两个开关同时开启（配置里已用 sub_configs 做折叠二次确认），
        # 缺一不可。运行时再强警告一次，确保用户明确知晓风险。
        unlock_enabled = bool(self.config_int("⚠️解锁未达标奇波", 0) and self.config_int("⚠️我已了解解锁风险", 0))
        self.log_info(
            f"奇波管理 规则={requirement} 页数={max_page} 名字目标={name_targets} 永不解锁={never_unlock_targets}"
        )
        if unlock_enabled:
            self.log_info(self.tr("【警告】已开启解锁：未达标的普通奇波将被解锁（奇特奇波与永不解锁名单除外）！"))

        # 若在主界面等其它界面启动，自动尝试进入奇波小屋（P -> Alt+图标）。
        if not self._try_enter_hut():
            raise WaitFailedException(self.tr("未能进入奇波小屋界面，请手动打开该界面后重试。"))

        # 核对小屋控件和页码即可确定起始页并立即开始扫描。不要在此要求六维可读：
        # 玩家可能已点选某只奇波、详情面板正在切换，等待六维会白等数秒；六维
        # 会在 _scan_slot 中逐只点击后读取，不依赖启动瞬间的详情状态。
        start = None
        poll = OcrPoll()
        for frame in self.loop(10, raise_if_time_out=False):
            if frame is None or self.is_loading_screen(frame) or not poll.due(self.active_time()):
                continue
            start = self._read_page(frame)
            if start is not None:
                break
        if start is None:
            raise WaitFailedException(self.tr("未检测到奇波小屋界面，请先打开该界面。"))
        if start > max_page:
            self.log_info(
                self.tr("当前在第 {start} 页，已超过设定的第 {end} 页，未扫描。请切换小屋或调大扫描页数。").format(
                    start=start, end=max_page
                )
            )
            return

        locked = 0
        unlocked = 0
        page = start
        while page <= max_page:
            self.log_info(f"开始扫描第 {page} 页")
            for row in _GRID_ROWS:
                for column in _GRID_COLUMNS:
                    action = self._scan_slot(
                        column,
                        row,
                        requirement,
                        settle,
                        unlock_enabled,
                        name_targets,
                        never_unlock_targets=never_unlock_targets,
                        page=page,
                    )
                    # 审查意见：上锁与解锁是相反方向的变更，不能都算作「已锁定」。
                    if action == SLOT_LOCKED:
                        locked += 1
                    elif action == SLOT_UNLOCKED:
                        unlocked += 1
            if page >= max_page:
                break
            if not self._goto_next_page(page + 1):
                self.log_info(self.tr("未能从第 {page} 页翻到下一页，提前结束扫描。").format(page=page))
                break
            page += 1
        self.log_info(
            self.tr("属性管理结束：上锁 {locked} 只，解锁 {unlocked} 只。").format(locked=locked, unlocked=unlocked)
        )
        self.info_set(self.tr("已锁定奇波"), str(locked))
        self.info_set(self.tr("已解锁奇波"), str(unlocked))
