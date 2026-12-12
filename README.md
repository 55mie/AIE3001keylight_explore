# KeyLight

**面向实体钢琴的 RGB-D 视觉感知与琴键动作识别研究工程**

KeyLight 研究低成本深度相机条件下的实体琴键识别问题，重点分析深度噪声、遮挡、局部运动和 RGB-D 特征融合对识别结果的影响。

## 核心内容

- RGB-D 深度预处理与 MAD 噪声估计。
- CNN 琴键分类及手部动作辅助识别。
- TCN 对位移、速度、加速度和可见性序列建模。
- 多模态置信度融合与动作状态判定。
- Astra Pro / OpenNI2 数据采集接口。

## 环境与运行

Python 3.10+：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

运行测试：

```bash
python -m pytest
```

生成数据并运行模型对比：

```bash
python scripts/make_dataset.py
python scripts/run_experiments.py --epochs 5
```

结果保存在 `experiments/results/`，图表保存在 `experiments/figures/`，模型权重保存在 `models/`。

## 阶段性结果

本组模型比较采用 5 类相邻键分类任务（无按压及 4 个相邻白键），共 480 个片段，每段 8 帧。训练与测试按 session 分组，避免相邻片段跨集合。

| 方法 | Top-1 准确率 | Macro-F1 |
|---|---:|---:|
| Depth-Rule | 20.0% | 6.7% |
| RGB-CNN | 22.5% | 16.1% |
| Depth-CNN | 20.0% | 11.7% |
| RGB-D-CNN | 20.0% | 6.7% |
| Motion-TCN | 41.7% | 36.5% |
| Late-Fusion | 37.5% | 33.4% |
| TCN（去除速度） | 30.8% | 23.0% |
| TCN（去除手部特征） | 50.0% | 45.4% |

本组指标来自受控生成的传感器扰动集（`generated_sensor_stress`），用于算法对照。

![RGB-D clip 与局部运动特征](experiments/figures/sample_rgbd_motion.png)

## Astra Pro 数据采集

安装与设备固件匹配的 OpenNI2 Python 绑定及 Orbbec runtime，并确认设备支持 Depth-to-Color registration。先采集空琴数据并建立深度基准：

```bash
python scripts/capture_astra.py --seconds 20 --output data/real_sessions/empty_take.npz
python scripts/build_baseline.py data/real_sessions/empty_take.npz --frames 24
```

将 `configs/keyboard_regions.example.json` 中的示例多边形替换为相机画面里的实际琴键坐标，再运行：

```bash
python scripts/run_live.py --baseline data/real_sessions/baseline.npz \
  --regions configs/keyboard_regions.example.json --seconds 30
```

## 硬件限制

当前识别效果仍然较差。Astra Pro 的结构光深度在琴键这种低纹理、窄间隙、浅行程场景中容易出现深度抖动、无效像素和边缘混合；白键间隙不能始终作为稳定的几何边界。手指遮挡还会使深度图测到手部表面，而不是琴键表面。RGB 与深度的采集时序也可能存在偏差。

在当前 5 类任务中，单帧 RGB、深度和直接 RGB-D 融合模型的准确率接近机会水平；时序模型有所改善，但整体仍不足以支持可靠的实体琴键输入。详细问题见 [硬件局限性](docs/hardware_limitations.md)。

## 目录结构

```text
keylight/       深度处理、几何分区、运动学、CNN/TCN 与融合
scripts/        数据生成、模型评估、Astra Pro 采集与实时分析
experiments/    实验配置、指标、预测结果与可视化
configs/        琴键区域配置
models/         训练权重与归一化参数
data/           传感器扰动样本与设备采集数据
tests/          单元测试与端到端测试
docs/           算法说明、硬件局限与实验分析
```
