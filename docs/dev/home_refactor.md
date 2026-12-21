# 家园操作与调度

[家园终端](../../src/gui/home_terminal_tab.py)是原生 Qt 页面，包含
「道具」「装备」「制作详情」「请求管理」四个页签。
常规道具制作、低库存补货、家园订单与目标装备锻造统一在此排队，
由顶部页签栏右侧「制作」按钮启动 `HomeProductionTask` 执行。
顶部页签栏右侧的「更新背包库存」通过
ok-script 的 `start_task` 启动一次性任务 `HomeInventoryTask`
（仅本次关闭「自动开始制作」，只扫描常规背包并应用补货规则）。
两个页面共用同一个任务实例，等待游戏启动时也能停止。
普通的界面刷新只读本地文件。

## 调用关系

```mermaid
flowchart TD
    GUI[家园终端] --> Facade[HomeTerminal 统一门面与惰性计划缓存]
    GUI -->|更新背包库存| Inventory[HomeInventoryTask]
    GUI -->|制作| Manual[HomeProductionTask]
    Inventory -->|refresh / run| Facade
    Manual -->|run| Facade
    Queue[SuperQueueTask] -->|queue_order / advance| Facade
    Order[HomeOrderTask] --> Harvest[一键收集]
    Order --> Board[看板读取与提交]
    Order --> Facade
    Facade --> Store[v3 账本与版本化快照缓存]
    Facade --> Planning[planning.py 纯状态规划查询]
    Facade -.->|按次传 task| Sched[TerminalScheduler]
    Planning --> Store
    Planning --> Planner[planner.py 纯函数算法]
    Sched --> Store
    Sched --> Planning
    Sched --> GameSession[HomeGameSession 随 task 生灭]
    GameSession --> Verifier[HomeVerifier 核对层]
    Verifier --> Harvest
    Verifier --> Scan[HomeInventory.scan_tabs / scan]
    GameSession --> Session[BuildingSession / BuildingCrafter 下单层]
    Session --> Nav[BuildingNavigator]
    Session --> OrdCrafter[OrdinaryCrafter]
    Session --> FgCrafter[ForgeCrafter]
    OrdCrafter --> Workshop[选料与批次核对]
    Workshop --> Panel[ProductionPanel]
    FgCrafter --> ForgePanel[ForgePanel]
    Panel --> Nav
    ForgePanel --> Nav
    Daily[HomeDailyTask] --> Harvest
    Daily -.-> Hatch[HomeHatchTask]
    Daily -.-> Incubate[HomeIncubateTask]
    Hatch --> Collector[孵化领取]
    Incubate --> Refill[逐桩补蛋]
    Refill --> Collector
    Collector --> Nav
```

## 模块分工

| 模块 | 职责 |
|---|---|
| [home_item_grid.py](../../src/gui/home_item_grid.py) | 基于 `QListView` + `QAbstractListModel` 的虚拟化网格与可搜索长下拉控件，内置按文件路径去重的异步 HiDPI 图标缓存（`IconStore`）、主题/字体绘制缓存与单字级拼音检索。`ItemGrid` 按常规物品 ID 显示库存、变化和可制作标记；`EquipmentGrid` 展示 132 件可锻造装备与上次盘点数；`SearchableChoiceBox` / `ChoiceListModel` 供规则弹窗和超级队列下单选择器复用 |
| [home_terminal_tab.py](../../src/gui/home_terminal_tab.py) | 「道具 / 装备 / 制作详情 / 请求管理」四页签（延迟初始化与按页签脏标记刷新）、统一的单页实时联动道具与装备追加下单弹窗（含 `MIN`/`MAX` 与「核对产物」开关）、详情页单条请求取消与总取消、规则管理及启动/停止操作 |
| [home_inventory_task.py](../../src/tasks/onetime/home_inventory_task.py) | `HomeInventoryTask` 通过 `HomeTerminal.refresh(self)` 扫描常规背包，开启「自动开始制作」时继续调用 `HomeTerminal.run(self)`；终端「制作」按钮通过隐藏的 `HomeProductionTask` 直接调用 `HomeTerminal.run(self)` |
| [home_order_task.py](../../src/tasks/onetime/home_order_task.py) | `HomeOrderTask` 提交现成订单并通过 `HomeTerminal.fulfil_orders(self, ...)` 登记缺口；开启「自动开始制作并提交」时用 `HomeTerminal.run(self, include_equipment=False)` 处理道具制作，与随队制作共用 `submit_reserved_orders` 核对交付 |
| [home_tabs.py](../../src/data/home_tabs.py) | 静态背包页签映射与公共值原语（`PARTICLES`、`TabKey`、`REGULAR_TABS`、`Order`、`item_output_tabs`、`recipe_input_tabs`、`equip_tab_key`、`bag_tab_items` 等），仅依赖标准库与 `src/data/home_*` |
| [terminal.py](../../src/home/terminal.py) | 纯数据与事务层：`TerminalState` 记录页签级新鲜度 `tab_updated`、按装备 ID 粒度的 `equip_updated`、库存与统一请求/批次/规则，不依赖 `planner.py` 或任何执行层；`TerminalStore` 用短锁与 `QLockFile` 原子保存到 `user_data/home/terminal.json`，内置按文件字节校验的版本化只读快照缓存；旧版 v1/v2 文件读取时重置为空过期账本 |
| [planner.py](../../src/home/planner.py) | 纯函数规划算法：`build_execution_plan` 按 `board` 优先、其余道具与装备严格 FIFO 顺序统一排产并合并共享中间物；`plan_items` / `plan_item_direct` / `plan_equipment` / `plan_equipment_direct` 与 `max_*` 供规划查询复用，`plan_orders` 选择可完整交付的订单组合。只依赖静态数据和标准库 |
| [planning.py](../../src/home/planning.py) | 无自动化依赖的状态规划查询层：将只读 `TerminalState` 适配为 `plan_state_execution`、`available_state_stock`、`preview_state`、`max_state_craftable` 与 `still_needed_verified` |
| [home_terminal.py](../../src/home/home_terminal.py) | 统一业务门面 `HomeTerminal`（及模块级默认实例 `home_terminal`）：收口界面、超级队列与各任务的账本事务、按快照版本号失效的惰性计划/可用库存缓存，以及显式接收 `task` 的按次执行入口（`refresh` / `advance` / `run` / `fulfil_orders`） |
| [session.py](../../src/home/session.py) | 随单次任务调用创建与销毁的 `HomeGameSession(task)`，聚合 `BuildingSession` 与 `HomeVerifier`，不挂到常驻门面实例上 |
| [crafter.py](../../src/home/crafter.py) | 统一建筑下单与会话层：`BuildingSession` 管理单次建筑列表索引、面板开/关、多栋同名建筑实例切换、全量空闲核对与返回主页；`BuildingCrafter` 协议与 `OrdinaryCrafter` / `ForgeCrafter` 将建筑面板操作标准化为无库存校验的结构化入队结果 |
| [verifier.py](../../src/home/verifier.py) | 统一核对层：`HomeVerifier` 负责收取家园产物（`claim`）并按需批量扫描常规页签、元素微粒弹窗与装备部位子页签（`verify_tabs` / `scan_full_regular`） |
| [scheduler.py](../../src/home/scheduler.py) | `TerminalScheduler` 接收局部 `HomeGameSession` 统一驱动道具与装备的单轮波次 `advance()` 与连续循环 `run()`：合并同轮跨建筑并行派发、按页签最小化核对、为不核对模式走零扫包快路径，并接入超级队列随队制作让位；不直接依赖图像、输入或页面导航模块 |
| [workshop.py](../../src/home/workshop.py) | `Workshop` 核对木材、草药、微粒与成品星级，补做前确认队列空闲 |
| [buildings.py](../../src/home/buildings.py) | `BuildingNavigator` 进入列表、检查遮挡、翻页索引可见建筑（含云游戏重叠视口像素去重）、双向翻页、打开和关闭详情及返回主页 |
| [production.py](../../src/home/production.py) | `ProductionPanel` 绑定导航器与目标建筑，查找配方、切换页签和品质、读槽位、设置数量、核对开工结果 |
| [forge.py](../../src/home/forge.py) | `ForgePanel` 封装锻造铺配方选择、多选一选料对齐、防误用定向织造图谱（`ForgeTargetingOccupiedError`）、队列空闲判定与批量开工确认 |
| [harvest.py](../../src/home/harvest.py) | `claim_home(task)` 退出建筑列表、关闭升级弹窗、收取建筑和牧场产物。终端、家园每日、订单和装备锻造共用 |
| [hatch.py](../../src/home/hatch.py) | `HatchCollector` 遍历孵化柱、避开通知遮挡、处理误入讨伐后的恢复。领取结果无法核实时抛出 `HatchClaimFailed` |
| [incubate.py](../../src/home/incubate.py) | `HatchIncubator` 复用领取流程，在离开每座桩之前按顺序补蛋，处理星结卡提示并核实入队 |
| [reading.py](../../src/home/reading.py) | 批量 OCR、简繁与空白归一化、比例解析、画面读取异常 `HomeReadError` |
| [inventory.py](../../src/home/inventory.py) | `HomeInventory.scan(items)` 扫描常规堆叠分类并按物品 ID 去重；`count_equipment(target)` 盘点单部位装备；`scan_tabs(tabs, equip_targets)` 在单次打开背包内合并读取微粒弹窗、指定常规页签与装备部位子页签 |
| [orders/board.py](../../src/home/orders/board.py) | 读取订单、复核提交按钮，按看板剩余数量确认交单 |

## 库存与请求

1. 第一次完整扫描只建立基准。
   此后每个物品的变化等于新数量减去基准数量，未持有的堆叠按 0 计算。平时与上次扫描比较，同一轮多次收取时与开工前比较。
   打开背包或切换分类时，只有新帧仍能确认入口或原分类才重试点击。
   翻页滚屏按每批 4 格、间隔 0.06 秒分批发送，
   避免冲穿虚拟列表预加载缓冲触发中段弹性回滚，
   并按底行位置将下一未读行对准 `y = 250` 附近。
   切换和滚动后，目标标签必须保持选中，物品网格连续稳定至少 0.18 秒后才读取数量。
   扫描失败保留上一次快照，标记过期。
   预览和排产使用库存副本。
2. 每次成功扫描都更新库存，按背包净增量重算未完成请求。每件只抵一次，来源不限。未完成时消耗物品会减少进度，重新获得同一数量不会重复计入。已达标的请求自动删除。
3. 规则仅在成功更新后检查。库存严格小于阈值时请求固定数量。同一物品有未完成请求或未核销批次时跳过。一次运行跨多轮扫描时，每条规则最多下单一次。
4. 终端按新增件数规划。看板先提交已备齐的订单，再复用这次一键收集，扫描背包并按整单预留成品。扣除库存和已有请求后，把缺口直接加入终端。回看板交单前标记快照过期，推迟下次扫描。
5. 首先预留固定材料，再分配可替换的木材和草药。
   启用元素石炉转换后可自动补制低阶材料能转换的中间物。
   九种元素微粒随常规背包扫描入账并计入预览与 `MAX`，
   在石炉开工前仍按面板核对。

例如已有 3 块软木板，雕刻需要 5 块。
计划先用 6 份软木做 2 块板，同时可以开工独立的石砖。
扫描看到 5 块木板后就可以用来雕刻。只看到 4 块时，登记现有库存和 1 块缺口，避免重复开工。
如果已经直接获得所需雕刻，雕刻请求立即完成，木板不再影响这条请求。

## 食物星级与选料

- 只有 `affects_quality` 为真的槽参与计算。每个槽一次只选一个堆叠，按每份用量加权。
  指定目标星级时要求 `Σ((原料星级 − 目标星级) × 用量) = 0`。
  例如暖洋洋炖菜的四槽用量是 2、4、2、2，选 5、3、4、5 星时加权均值为 4，
  选 2、4、5、3 星时为 3.6，后者预览显示 3 星并有升星概率，不能用于指定 3 星。
- 先尝试同星，再用精确混星补齐。按库存拆批，必要时回溯调整组合。
  为保证大额缺料请求的界面响应，组合搜索有上限，未找到完整方案时按目标星级列出缺口。
  预估磨坊用料时合并同一作物的直接消耗和加工消耗。无星辅料仍按实际用量扣除。
- 指定星级逐槽比较计划和星标，必要时手动选料。开工前两帧核对原料星级与成品星级一致，不再额外拦截升星概率。
  不限星级使用游戏的高或低品质优先开关。手选后按钮文字可能不变，已在目标档位时先切走再切回。
  只检查选料方向、各槽实际星级与计划一致且能读出成品星级，允许概率升星。核对失败不点击开工。
- 不限星级的请求键为 `-(2 × 配方 ID + 方向)`，高品质方向为 0，低品质为 1。
  背包、增量和看板只使用真实物品 ID。补货阈值使用同一配方的各星级库存合计。
  与指定配方或其他自动选料批次共用原料或成品时分轮执行，避免抢料或重复核销。
  先分配指定星级，再将同一配方各星级剩余的有符号差值相加，按下单顺序抵扣不限星级请求。
  例如一星减少 2 件，四星增加 3 件，不限星级的净增量为 1 件。
  指定星级只能使用下单后新增的对应成品。不限星级已入包 1 件时再下同星级的订单，
  重复扫描相同库存仍保留原来的 1 件进度。

## 建筑与批次

`BuildingNavigator` 进入列表并定位候选格。打开详情后在同一帧核对建筑与槽位。位置只在本轮访问中有效。满槽时优先换同类空闲建筑。

常规道具的计划保留总需求。`TerminalScheduler._dispatch` 按剩余需求、可用原料
和配方的 `batch_limit` 限制单槽数量。
每次只按确认开工的数量扣减本轮可用原料，余量继续排队。槽位用完后，下一轮按背包实际缺口重新排产。

`ProductionPanel.start_batch` 在点击前复核配方、选择的原料、数量、缺料红字和空槽数。
游戏下调数量时，只有读数确实变化并稳定，且无法由漏输目标数字得到该值时，才采用实际预览。否则重新输入，超时不提交。
通过 `before_start` 只持久化一次待核对数量。仅在原配方、选料、数量和空槽仍一致时节流补发，出现槽位变化立即停止补发。
连续两帧确认空槽恰好减少一格时转为制作中，不读取槽位产量。
点击结果不明时停止，保留待核对数量。

同一轮不同时生产和消耗同一物品，以免净变化掩盖入包数量。
手动制作、库存刷新、家园订单和随队制作共用 `apply_full_scan` /
`apply_tab_scan`（均传入 `still_needed_verified`）。
回访先一键收取并查包，不等待原槽位完成。
新开工的槽位信息用于安排首次回访；扫描后按剩余需求和待办保留仍未结清的运行批次及其槽位与预计时刻，待需求结清或空闲重排确认后清空运行批次。
用户停止后，游戏中已开工的批次继续运行。

v3 账本统一道具与装备模型，不再迁移 v1/v2 旧文件（读取到旧版本时重置为空的过期账本，提示用户刷新一次库存）。主要字段及语义如下：

- `tab_updated` 按常规页签键 `("bag", tab_id)` 记录新鲜度，`equip_updated` 按
  装备 ID 独立记录盘点新鲜度（扫同部位另一件装备不会刷新未扫描装备的有效性）。
  局部页签扫描只覆写被扫页签与目标装备的库存并保留其余条目，只有全部常规页签
  新鲜时（`has_full_regular_stock`）才会触发补货规则。
- `stock` 保存常规物品与元素微粒计数，`equip_stock` 保存装备部位盘点计数。
  波次仍存在时 `delta` 相对开工前的 `wave_stock` 计算，否则相对上一次库存计算。
- `requests` 统一存放
  `CraftRequest(kind="item"|"equip", verify_output=True|False, ...)`：
    - **勾选「核对产物」（`verify_output=True`，默认）**：规划器递归展开中间物，
      界面 `MAX` 计入中间物，回访扫描本波涉及的原料页签与产物页签，
      按净增量核销；家园订单（`source="board"`）与补货规则（`source="rule"`）
      强制开启核对。
    - **取消勾选「核对产物」（`verify_output=False`）**：视为直接按现成配方下单
      「制作次数」，规划器与界面 `MAX` 均**不展开中间物**，且隐藏道具弹窗的
      元素石炉开关；若原料不与 `delivery` 重叠则跳过扫包直接进建筑下单，
      确认入队即累加 `queued` 结单（并标脏输入与输出页签）；仅在原料与
      `delivery` 重叠时局部扫描重叠页签以保护订单预留。
    - 两种模式统一由 `queued` 记录下单层确认入队的客观次数、由 `done` 记录
      核对层确认入包的数量（不核对模式恒为 `0`，界面「已入包」列显示 `—`）。
- `request_base` 同时按真实物品与装备 ID 保存未结请求的起算数量（多个同目标
  请求按 FIFO 依次核销，互不重复计入）。指定物品与装备另存 `baseline`；
  过期或待核对期间下单标记 `awaiting_baseline`，首次扫描对应产物页签只锁定
  起算基准而不抵扣历史增量。单条取消经
  `HomeTerminal.cancel_request(request_id)`（传 `still_needed_verified`）会保留同目标
  兄弟请求的已核销基准、清理仅归属该请求的 `running`/`uncertain` 批次（若移除
  `uncertain` 则标脏涉及页签），并在取消 `board` 请求时同步清理对应订单预留。
- `running` 存放自描述的 `RunningBatch`（含 `building`、`slot`、`quantity`、
  `eta_at`、`visible_buildings`、`verify_tabs` 与开工前原料快照
  `consumed_snapshot`）。`uncertain` 存放待人工核对的 `UncertainBatch`，
  存在未核对批次时禁止自动补开，需用户在终端确认「已核对」或刷新库存核销。
- `issued` 保存本轮已触发的补货规则。常规道具仍有待办、在制或待核对批次时保留，全部结清后清除。

[超级队列](super_queue.md)的「终端下单」成员同时支持常规道具、不限星级料理与
可锻造装备（并支持勾选/取消「核对产物」）；每次调用
`HomeTerminal.advance(self, ..., include_equipment=True)` 最多处理一轮并行波次
（可同时派发常规道具与装备锻造），波次未完成时按预计时刻交出控制权给巡游或
定时任务。
补做前仅在需要重排或概率锻造结束时检查相关建筑队列是否全部空闲且可见数量未减少；概率锻造在未掉落目标装备时若观察到原料消耗，也会向超级队列喂狗防止误判无进展超时。
家园终端的库存刷新只收取和完整扫描常规背包一次，不会启动新批次。

启用「自动开始制作并提交」或随队制作时，
`delivery_orders` 逐单保存物品和需求数量，`delivery` 保存汇总预留。
自动模式续跑原订单时，先收取并扫描背包，再按最新缺口投料。随队制作重启后接手上次未做完的订单，也须在本次运行中查包。
新接的订单复用本次看板规划时的扫描结果。查包失败时保留原订单和预留，不开工或交付。
开始交付前将 `deliver_after` 置零并标记库存过期，避免异常退出后自动重交。每次点击前用新帧核对可提交按钮、图标和需求数量。
只有订单数按预期减少才从账本移除一张匹配的订单。部分成功时保留其余预留并停止派发，等待用户核对。
旧账本若只有回访数量，保留预留供人工处理。换绑账号要求所有道具与装备待办、批次和预留已处理，换绑后必须重新扫描库存。

一次成功的看板重算会替换旧的 `board` 请求。删除旧请求时，将已抵扣的部分计入共用库存基准，避免其他请求重复抵扣这部分库存。
每次查包后，按订单总需求减去现有库存和同物品其他待办的剩余数量，更新看板缺口。
需求 70 件、库存从 68 降到 67 且没有其他待办时，缺口增为 3 件。
原订单仍等待自动交付时，已齐备的物品再次出现缺口也能按原来的 `delivery_kiln` 设置补做。旧账本优先沿用未完成看板请求的元素石炉设置，缺少记录时默认关闭转换。
关闭自动交付时，库存达标后结束制作。自动交付开始前也会清空 `delivery_kiln`。这两种情况下都保留尚未确认交付的预留，后续库存下降不会触发补做。
有已开工批次和原交付清单时，启用自动制作的订单任务会先完成原计划，只回访原订单。关闭自动制作时只接续已开工的批次，再读看板。
缺料退避使库存过期，下一次调度重新检查背包。已满足交付条件的快照保留到回访看板。

账本只有一个活跃账号。`saved_rules` 按账号保管非活跃补货规则，当前规则仍在 `rules`。
多账号日常每次切号前检查终端待办并将已盘点的库存标记为过期。执行订单和库存任务时核对已绑定的终端账号。确认换绑时清除旧库存。
编辑窗口提交时核对打开时的账号，避免把旧窗口的请求写进新账号。

家园每日通过 `DailyFeature` 选择只领取或领取后补蛋，再按需买种子。孵化桩从当前屏向下按行列倒序检查，误退到外层时丢弃旧坐标，只重扫一次。买种子、地图传送和页面拓扑仍由原模块负责。

### 自动孵蛋

孵化桩按五列展示奇波蛋。`src/image/home_hatch.py` 通过巢右下角的麦秆定位，滚动后只读完整格子。
本桩的蛋会移到列表前部并出现状态条或完成标记。其他桩的蛋仍在原位置，列表上可能没有标记。
任务会跳过本轮已放入的蛋，遇到无法从列表判断的蛋时查看右页。只有选中光圈、特殊标志设置、星结卡用量、
「开始孵化」和空位数都符合预期，才允许点击开始。原状态未变时按间隔重试，弹窗或槽位变化后停止点开始。右页显示「取消孵化」时不会提交。

点击开始后，只要看见弹窗就停止重试开始，即使首帧还读不清正文。
任务核对孵化提示和单张星结卡用量，同时比较空框与已勾选模板。
日文问句会换行，勾选框也随之下移。先勾选「本次登录不再提示」，在新帧看到已勾选才确认。
确认后，只有同一消耗正文和勾选状态持续可见，才能间隔至少 1.5 秒补点一次。
输入设备拒绝的点击仍需等待重试间隔，不计入确认次数。
弹窗和队列同时可见时，空位一旦改变就停止输入。正文改变或弹窗消失后也只观察结果。
等弹窗消失，再连续两帧核实空位恰好减少一格，才处理下一颗。
超时后保留待核对状态。

### 装备锻造与统一调度闭环

锻造铺产出随机掉落且不可堆叠的装备，在家园终端「装备」页通过统一
`CraftRequest(kind="equip")` 下单，由 `build_execution_plan`、`ForgeCrafter` /
`ForgePanel`、`HomeVerifier` / `HomeInventory.scan_tabs` 与
`TerminalScheduler` 纳入同一波次调度闭环：

1. **按需页签扫描与常规隔离**：常规「更新背包库存」只扫五类常规堆叠页签与
   微粒弹窗，不进入背包装备页，也不清空 `equip_stock` 或装备请求。
   执行装备核对时，`HomeVerifier.verify_tabs()` 调用
   `HomeInventory.scan_tabs()` 在单次背包会话内只扫描目标装备所属部位子页签
   （武器、上装、下装、头饰、手饰）及涉及的原料/微粒页签；
   使用 `94×94` 双掩码匹配目标图标并结合视口底界与相邻页重叠行去重精确计数。
2. **核对模式（`verify_output=True`）**：支持同目标装备追加下单；首次扫描
   锁定起始基准 `baseline = have`（若目标装备部位页签已新鲜且无待核对批次
   则下单时直接锁定），之后与常规道具统一走 `request_base` + FIFO 净增量核销
   （`done` 达标自动移除请求，多个同目标请求互不重复计入）。
   规划器按 `board` 优先、其余按加入顺序（FIFO）统一分配共享库存与微粒，并按
   候选配方优先级（掉率降序、元素微粒升序、难度升序，跳过已记录在
   `locked_recipes` 的未解锁配方）选出最优配方：
   若缺少可制作中间材料，先由同一 `TerminalScheduler` 在常规工作台/纺车/熔炉生产
   中间物（不同装备或道具共用的核对模式中间物自动合并为单条作业），再进入锻造铺；
   若中间物与独立常规道具无冲突，可在同一波并行跨建筑派发。
   每波最多排满锻造铺 4 槽（接受 ≤3 件有界溢出以减少往返开销），回访时收取产物
   并批量核对原料与目标装备部位。
3. **不核对模式（`verify_output=False`）**：直接取首选配方下发 `quantity` 次
   锻造，跳过中间物展开与背包核对（仅在原料与 `delivery` 重叠时局部扫描原料
   页签并按余量封顶），确认入队即累加 `queued` 结单（同时标脏输入与目标部位
   页签）。
4. **锻造面板防呆**：`ForgePanel` 在点击前对齐规划器选定的多选一原料
   （`select_planned_materials`），缺料时通过选料弹窗自动替换替代原料，
   检测 `-`/`+` 数量控件拦截未解锁的「前往委托」（返回 `RECIPE_LOCKED`
   供调度器自动回退下一候选配方），并强制校验定向槽为空（非空时抛出
   `ForgeTargetingOccupiedError`，绝不误耗织造图谱）。
   点击前持久化 `UncertainBatch`，确认空槽减少后转为 `RunningBatch`，未确认批次需用户在终端点击「已核对」后再继续。

## 扩展与回归

[依赖测试](../../tests/test_home_architecture.py)检查模块导入方向。
共享组件不导入任务入口、GUI 或业务调度。
单帧识别放在 `src/image/`，跨帧操作放在 `src/home/`。
新增资源遵守[目录职责](development.md#目录职责)和[配方提取约定](development.md#家园配方和家园终端)。

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
uv run --locked python -m unittest discover -s tests -p "test_home*.py"
uv run --locked python -m unittest `
    tests.test_daily_feature tests.test_task_login_patch `
    tests.test_seed_shop_task tests.test_extract_home tests.test_extract_recipes
```

实机检查重点包括收集弹窗、跨页建筑定位、品质和选料切换、并行批次结束后的扫描次数、停止恢复和看板交单。
