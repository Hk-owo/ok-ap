# 自定义战斗调度器接口

自定义调度器继承 `src.combat.BaseScheduler` 并实现 `run()`。入战后，框架先识别实机队伍，再用 `META["scheduler"](combat)` 创建本场调度器。调度器通过 `self.combat` 读取状态并决定何时出招、切人或结束调度。

## 建立和启用方案

将以下三个文件放在 `user_data/combat/starborn_demo/`。在「战斗方案」页点「刷新」并选择该方案，下一场战斗生效。

**`characters.py`**

```python
from src.char.base_char import BaseChar


class Starborn(BaseChar):
    def do_perform(self):
        if self.cast_skill_once("e").sent:
            self.normal_attack(2)
```

**`rotation.py`**

```python
from src.combat import BaseScheduler

from .characters import Starborn


class StarbornScheduler(BaseScheduler):
    def run(self):
        combat = self.combat
        starborn = combat.require_char(Starborn)
        for _ in combat.frames():
            if not combat.state.hud_visible:
                continue
            if combat.get_current_char() is not starborn:
                combat.switch_to(starborn)
            starborn.perform()
```

**`meta.py`**

```python
from .characters import Starborn
from .rotation import StarbornScheduler

META = {
    "name": "自定义星临者",
    "scheduler": StarbornScheduler,
    "chars": (Starborn, None, None),
}
```

- `scheduler` 可以是具体的 `BaseScheduler` 子类，也可以是接受 `combat` 并返回新实例的工厂。要复用默认轮换，可继承 `DefaultScheduler` 并覆写 `choose_opener()`、`choose_switch_target()` 或 `step()`。
- `chars` 固定三项。具名项按角色身份匹配，可以随实机槽位换序。自定义类可继承内置角色，或者像示例一样用稳定类名直接继承 `BaseChar`。填 `None` 的队员使用已识别角色的内置动作，未知头像使用 `BaseChar`。
- 可选的 `matches_team(names)` 接收按实机槽位排列的稳定角色名元组。通过界面选择的方案缺少必需队员或匹配失败时，本场使用内置方案。宿主直接向 `Combat` 提供固定元数据时，这些条件会触发 `CombatTeamError`。

## 取帧、队伍和切人

| 接口 | 行为 |
| --- | --- |
| `combat.frames()` | 每轮取新帧、更新共享状态并检查战斗。帧动作已经消耗的帧不会交给循环体。循环中检查 `state.hud_visible` 可避开 HUD 遮挡期。 |
| `combat.update_state(frame=None)` | 用现有画面同步出战槽位、首领、印记、时钟和计时器。省略参数时使用任务当前帧。HUD 不完整时返回 `None`。 |
| `combat.get_current_char()`、`combat.chars` | 读取上次确认的出战者或按 HUD 顺序读取队员。HUD 暂失时仍可能保留出战角色记录。 |
| `combat.has_char(类或稳定名)`、`combat.require_char(类或稳定名)` | 前者查询首个匹配队员并在无匹配时返回 `None`。后者要求恰好一个匹配，传类时还检查实例类型。 |
| `combat.switch_to(target, post_action=None, *, abort_on_unexpected_switch=False)` | 发键并等待 HUD 确认。确认目标后调用 `post_action(target)` 并返回目标。设为 `True` 时，观察到第三名角色上场便返回该角色，跳过后续动作。切人超时抛出 `SwitchTimeoutException`。 |
| `combat.slot_state(char)`、`combat.allies_acted_since(char, since, predicate=None)` | 前者读取最近切入、切出与行动时间。后者检查选中的其他队员是否都在指定时间之后完成过行动。 |
| `combat.on_switch_cooldown(char)`、`combat.skill_cooldown_blocks_turn(char, allow_burst=True)` | 分别查询切人冷却和已记录的技能冷却。切出前记录星鸣 E 倒计时与星决 R 是否就绪。设置 `allow_burst=False` 可要求 E 冷却结束。 |
| `combat.sleep(seconds)`、`combat.check_combat()` | 用宿主任务的暂停感知计时等待或检查脱战。等待期间会按框架设置运行战斗检查。 |

当调度器返回时，宿主负责角色收尾。宿主可在 `combat_once()` 返回后检查 `combat.last_result.outcome`、`reason` 和 `duration`。

## 角色动作

| 接口 | 行为 |
| --- | --- |
| `char.perform(action=None)` | 运行 `do_perform()` 或指定的无参动作，并记录行动起点与正常结束时间。返回 `PerformResult.RETRY`、行动中途换人或有挂起抢占时，不记录正常结束。 |
| `char.action_frames(time_out)`、`char.wait_action(duration=0)` | 迭代当前角色可操作的帧，或等待可操作帧。手动换人、脱战和允许的抢占可以让动作提前交还控制。 |
| `char.skill_ready(key, frame=None)` | 查询小写 `r`、`e`、`q`。传入已有帧时只查询该帧。 |
| `char.cast_skill(key)`、`char.cast_skill_once(key, settle=0.35)` | 前者可以重试并返回是否确认施放。后者最多发一次键，返回 `SkillCastResult`。用 `.sent` 判断是否已发键，与 `SkillCastResult.CONFIRMED` 比较可判断是否已确认。 |
| `char.normal_attack(count=1, interval=None, down_time=None)`、`char.hold_attack(duration, settle=0, stop_when=None)` | 短按或长按普攻。长按可传入按帧判断的停手条件。 |
| `char.dodge()`、`char.jump()`、`char.block()` | 在当前角色可操作时发出闪避、跳跃或格挡输入。返回值表示是否发出了输入。 |

自定义调度器可按 `PerformResult.RETRY` 决定是否留场重试。枚举可从 `src.char.base_char` 导入。

## HUD 状态和时间

- `combat.state.boss` 提供 `present`、`fury`、`broken`、`can_break_shield`。默认调度器会处理 F 破盾提示。接管 `run()` 时，可以按方案需要读取这项状态并处理。
- `combat.state.element_marks` 按 `fire`、`water`、`ice`、`wind`、`wood`、`earth`、`lightning`、`light`、`dark` 读取队伍印记数。HUD 短暂遮挡时保留上次确认值。
- `combat.state.buff_icons` 提供场上栏 `.active` 和按槽位排列的队伍栏 `.team`。每个条目的 `.attribute` 可为空。HUD 遮挡或尚未取样时，读数可为 `None`。
- `combat.state.clock.now` 是本场逻辑秒数。切人或队伍 HUD 遮挡期间冻结。`char.last_perform_end` 等槽位时间以任务活跃时间记录，分别用各自的时间基准计算间隔。
- `combat.state.timers` 与 `char.timers` 共用同一套定时器。可用 `set(key, duration)`、`set_until(key, clock.now + duration)`、`is_active(key)`、`remaining(key)`、`cancel(key)`。把只在当前角色驻场时使用的键开头设为 `("action", char.index)`，切出时底座会清理。跨切人保留的 Buff 可使用 `("buff", char.index, "你的标识")`。[计时器详细接口](combat_timers.md)

## 事件与抢占

- `combat.state.events.drain()` 按入队顺序取走所有现有事件。`CombatEvent` 提供 `name`、`source_index`、`timestamp`、`payload`，其中 `source_index=None` 表示全局事件。例如首领进入 BREAK 时发出 `boss.broken`。角色可用 `char.emit("事件名", ...)` 发出带本角色槽位的事件。
- `combat.request_preempt(target, reason="", post_action=None, priority=0)` 登记一次待执行请求。高优先级或同级新请求会替换当前请求。切换已确认的出战槽位时，底座会清除旧槽位事件和挂起请求。
- 要让自己的调度器在角色动作中响应事件，可临时设置 `combat.frame_action`。此回调在动作循环和等待时也可能运行。回调中登记抢占，返回后由动作的让出点交还控制权。用 `try/finally` 恢复原回调。
- 调度循环在安全的交接点调用 `should_yield_perform()` 检查抢占是否可让出，再用 `consume_preempt()` 取走请求。自行解析并验证目标，然后调用 `switch_to(target, post_action=request.post_action, abort_on_unexpected_switch=True)`。把切人留在调度循环里，避免在动作或帧回调中重入切人。
- `with char.uninterruptible():` 默认屏蔽协作抢占、帧动作和切人。可用 `frame_action=False` 或 `switch=False` 单独放行。主动切出受保护的角色会抛出 `PreemptBlockedError`。

## 红黄光防御与锁敌

- 「自动战斗」入场时检查目标锁定，未锁定时尝试按中键。其他宿主可调用 `combat.acquire_target()`，得到镜头转向后的新帧。
- 开启「自动闪避与弹反」后，任务响应红光闪避和黄光弹反。输入成功后可从事件队列读取 `combat.flash_red` 或 `combat.flash_yellow`。
- `combat.send_flash_signal(FlashSignal(...))` 向已绑定的异步监控器发信号。返回 `False` 表示没有绑定监控器，返回 `True` 表示信号已入队。可从 `src.combat` 导入 `FlashSignal` 和 `FlashSignalKind`，用 `SET_MODE` 和 `allow_red`、`allow_yellow` 控制各颜色是否响应。
