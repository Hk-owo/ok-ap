# 家园规划架构决策索引

2026-12-15 · [实现设计与验收矩阵](design-doc-home-planning.zh.md) · [上下文图](home-planning-context.svg) · [目标架构图](home-planning-target.svg)

共享数据层、规划底座、默认包和建筑接口已在 `src/home/` 落地。默认包使用有限搜索的混合求解器。当前接入范围与测试入口见[首版实现](design-doc-home-planning.zh.md#82-首版实现与边界)。

| 编号 | 决策 | 主要影响 |
|---|---|---|
| H001 | [运行期共享状态与生产链](adr-home-h001-state.zh.md) | 数据边界、库存和订单读取 |
| H002 | [短期按运行结束，长期按周期保存](adr-home-h002-demands.zh.md) | 进度文件、重置与中断 |
| H003 | [混合优先级与按需派生](adr-home-h003-allocation.zh.md) | 资源分配和材料依赖 |
| H004 | [规划算法和规则整包替换](adr-home-h004-package.zh.md) | 导入入口与插件契约 |
| H005 | [建筑级动作、事件插队与运行边界](adr-home-h005-runtime.zh.md) | 队列、等待和模块迁移 |
