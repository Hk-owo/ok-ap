# 闪光奇波图标识别

刷闪和巡游使用两份 YOLO26n 单类权重。
检测框覆盖蓝紫徽章、金色底座和边缘星饰。距离数字和外光圈留在框外。
主体仍可辨认时标整枚徽章的边界，完全过曝或被遮住的动画帧由后续清晰帧确认。

## 截图如何进入模型

| | 小地图 | 野外 |
| --- | --- | --- |
| 发布文件 | `assets/models/yolo/shiny_minimap.onnx` | `assets/models/yolo/shiny_field.onnx` |
| 1920×1080 取景 | 原图半开区间 `[17,273) × [0,256)`。256×256 方框围住以 (145,123) 为中心的小地图，顶部贴住客户区 | 等比缩至 960×540，在缩小后的画面遮住同一个小地图方框 |
| 其他客户区 | HUD 以左上角为原点，按 `min(宽/1920, 高/1080)` 缩放裁区，截取后统一为 256×256 | 长边始终为 960，短边保留宽高比 |
| 训练输入 | 256×256 | 等比图由训练器以灰值 114 居中补到 960×960 |
| 验证、推理 | 256×256 | `rect=True`，短边只补到 32 的倍数。16:9 输入为 960×544，上下各补 2 行 |
| 检测层 | P3，步长 8 | P3，步长 8 |

`src/yolo/shiny_views.py` 定义训练、回放和应用共用的几何变换。
小地图在 1080p 的 BGR 帧上直接切片。野外在缩小图或副本上填充遮罩，
调用方可继续用原帧画框、发通知和定位。

两个模型各自保留官方 YOLO26n 到 P3 的特征提取层，只在步长 8 的 P3 上预测。
野外在 960×544 输入上评估 8,160 个网格位置。
每个位置预测一个类别分数及四个边距，发布图先选前 64 个位置再解码坐标。
客户端每个视图运行一次网络，只在多个候选越过阈值时做重叠抑制。
Windows ML 遵循「推理设置」，OpenVINO 后备路径复用推理请求。

## 供任务和路线调用的接口

- `special_kibo_badges(frame)` 先产出小地图，再产出野外，
  返回 960×540 参考坐标下的 `ShinyBadge`。框与小地图圆相交即可覆盖贴边图标。
- `special_kibo_markers(frame)` 和 `confirmed_markers(frame, map_hud, map_text)`
  延续路线的右耳坐标约定。小地图锚点位于框宽的 64%、高的 30%，
  野外分别为 67%、25%。旧版路线传入的 HUD 和 OCR 回调仍可保留。
- 通用任务的 `yolo_detect("shiny")` 通过模型注册表调用同一双视图实现，
  返回调用方图像坐标。指定 `box` 时在原图检测并按框中心过滤，
  指定 `conf` 时同时应用于两路。战斗用的红色锁定星标由 `has_kibo_target_lock` 识别。
- 刷闪暂停时，`screenshots/notification/` 保存带框通知截图。
  巡游登记新的闪光发现时写入 `screenshots/shiny/`。绘框使用检测帧的原分辨率副本，
  发送和保存沿用项目的 UID 遮挡设置。

## 标注、训练与回放

原始标注按 960×540 参考系保存整框。保留来源路径、采集分组、原始文件哈希、
训练/验证归属及待定坐标。合成样本保留背景和供体。
采集新帧时使用 `capture_manual_frame(device_manager)`，并按项目设置遮挡账号信息。
录制片段应按地点和时间段拆分，训练供体及其派生图放在同一侧。

本地完整数据位于 `data/shiny_yolo26/`。各数据集的 `data.yaml` 使用相对路径，
`images/` 和 `labels/` 可直接用于 Ultralytics。`samples.json` 记录逐图来源和标签，
`sources.json` 和 `raw/` 对应历史整帧，`replay.json` 保存逐组评测真值。
训练依赖由仓库的 `train` 组管理。

训练报告和曲线随本地数据保存。该目录的 `REPORT.md` 记录双模型训练与验收，
`field_p3_comparison/REPORT.md` 记录野外 P2 与 P3 的对照结果。

以下命令从已保留的数据训练新实验。每次使用新的运行名，以保留已有检查点。

```powershell
$data = "data/shiny_yolo26"
uv run --locked --group train python -m tools.train_shiny $data minimap `
    --weights "$data/yolo26n.pt" --name map_repeat --epochs 45 `
    --ranked --one-to-many
uv run --locked --group train python -m tools.train_shiny $data field `
    --weights "$data/yolo26n.pt" --name field_repeat --epochs 36 `
    --ranked --one-to-many
uv run --locked python -m tools.benchmark_shiny $data "$data/replays/repeat"
uv run --locked python -m unittest discover -s tests -p test_shiny_detector.py
```

回放按视图在 960×540 坐标下进行一对一匹配，右耳容差 6 像素。
重复框计为误报，人工待定位置单独记录。对于使用旧格式的点位 JSON，
可以继续通过 `python -m tools.evaluate_shiny` 评估和保存预测。

野外训练默认使用单 P3，复现 P2 基线时指定 `--field-head p2`。
