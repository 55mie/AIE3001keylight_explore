# 数据说明

`sensor_test_v1.npz` 为受控生成的传感器扰动数据集（`data_kind=generated_sensor_stress`），用于分析低信噪比、深度缺测、手部遮挡和 RGB-D 轻微错位对模型的影响。噪声模型参考低成本结构光深度的常见观测特征。

数据字段：

- `clips`：`[N, T, 4, H, W]`，RGB 三通道和归一化深度残差一通道。
- `features`：`[N, T, 28]`，包含局部深度、可见性、一致性、速度和手部线索。
- `labels`：0 为无按压，1–4 为四个相邻白键。
- `hand_labels`：0 无手、1 悬停/非按压手部、2 与按压相关的手部动作。
- `groups`：完整采集组编号，训练和测试按组隔离。
- `sensor_conditions`：深度噪声、遮挡参数和无效深度比例。

Astra Pro 原始采集由 `scripts/capture_astra.py` 保存，数据标记为 `data_kind=real_rgbd`，与生成数据分开管理。
