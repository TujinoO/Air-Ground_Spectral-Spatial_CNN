# AG-S²CNN: Air-Ground Spectral-Spatial CNN

AG-S²CNN（空地协同光谱-空间卷积神经网络）是一个面向高海拔荒漠区伟晶岩型锂矿预测的深度学习模型。该模型通过融合卫星高光谱影像和地面实测光谱数据，实现对微弱锂矿化信息的精准识别。

## 核心创新点

1. **空地协同双流架构**: 同时处理卫星高光谱与地面标准光谱，实现跨模态约束
2. **目标导向二分类任务**: 当前脚本默认聚焦 `Rich Ore Pegmatite`（富矿伟晶岩）与背景分离
3. **困难负样本挖掘 + 分离约束**: 在 BCE 基础上叠加 Hard Negative Mining 与 separation margin，提升目标/背景可分性
4. **密集推理与去点阵可视化**: 支持 stride 采样推理并进行平滑重建，输出干净热力图与叠加图
5. **地理坐标论文制图**: 主图自动读取 GeoTIFF 地理信息，优先转换到经纬度并支持 DMS 轴标注

## 项目结构

```
ag-s2cnn/
├── models/              # 模型模块
│   ├── ag_s2cnn.py     # 主模型和子模块
│   ├── layers.py       # 基础层（ResNetBlock2D, Inception3D）
│   └── __init__.py
├── utils/               # 工具模块
│   ├── dataset.py      # 数据集和数据增强
│   ├── loss.py         # 损失函数
│   ├── metrics.py      # 评估指标
│   ├── logger.py       # 日志系统
│   ├── visualization.py # 可视化工具
│   ├── file_utils.py   # 文件工具
│   └── __init__.py
├── tests/               # 测试模块
│   ├── test_*.py       # 单元测试和属性测试
│   └── __init__.py
├── examples/            # 使用示例
│   ├── demo_training.py        # 训练示例
│   ├── demo_inference.py       # 推理示例
│   ├── demo_data_preprocessing.py  # 数据预处理示例
│   └── demo_loss_metrics.py    # 损失和指标示例
├── docs/                # 文档
│   ├── config_cli_usage.md     # 配置和命令行使用
│   ├── error_handling_implementation.md  # 错误处理
│   ├── loss_metrics_usage.md   # 损失和指标使用
│   └── training_pipeline_usage.md  # 训练流水线使用
├── config.py            # 配置管理模块
├── config.yaml          # 配置文件示例
├── train.py             # 训练脚本
├── predict.py           # 独立预测脚本
├── requirements.txt     # 依赖项
├── setup.py             # 安装脚本
└── README.md            # 项目说明
```

## 安装

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- NVIDIA GPU（推荐 RTX 5060 或更高，可选）

### 安装步骤

1. 克隆仓库（或下载代码）

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 或使用 setup.py 安装：
```bash
pip install -e .
```

### 依赖项

主要依赖包括：
- `torch>=2.0.0` - PyTorch 深度学习框架
- `numpy>=1.21.0` - 数值计算
- `pandas>=1.3.0` - 数据处理
- `scikit-learn>=1.0.0` - 机器学习工具
- `matplotlib>=3.4.0` - 可视化
- `seaborn>=0.11.0` - 统计可视化
- `rasterio` - GeoTIFF 读写与坐标转换（处理 .tif/.tiff 必需）
- `pyyaml>=5.4.0` - 配置文件解析
- `tqdm>=4.62.0` - 进度条
- `hypothesis>=6.0.0` - 属性测试
- `pytest>=7.0.0` - 单元测试

完整依赖列表请参见 `requirements.txt`。

## 快速开始

### 1. 准备数据

准备以下数据文件：
- 高光谱影像（推荐 GeoTIFF，脚本可读取地理参考；也支持 `.npy`）
- Ground Truth 标签图（与影像同尺寸，推荐 GeoTIFF）
- 地面标准参考光谱库 `gsrsl.npy`（字典: `{class_id: spectrum}`）

### 2. 配置模型

编辑 `config.yaml` 文件，设置数据路径和超参数：

```yaml
model:
  num_bands: 297
  spatial_size: 25
  num_classes: 1

training:
  batch_size: 8
  learning_rate: 0.001
  num_epochs: 20
  background_sample_ratio: 5.0
  hnm_ratio: 0.5
  hnm_weight: 0.2
  separation_weight: 0.2
  separation_margin: 0.06

labels:
  target_class_name: "Rich Ore Pegmatite"
  gt_target_labels: [1]
  gsrsl_target_labels: [0, 1, 2]
  background_class_index: 0

visualization:
  dense_stride: 4
  probability_threshold: 0.6

data:
  image_path: "D:/.../image.tif"
  ground_truth_path: "D:/.../label.tif"
  gsrsl_path: "D:/.../gsrsl.npy"
  output_dir: "D:/.../output"
```

### 3. 训练模型

使用命令行训练（默认就是 `train` 模式）：

```bash
python train.py --config config.yaml --mode train
```

可选参数示例：

```bash
# 覆盖批量大小、轮数和学习率
python train.py --config config.yaml --batch-size 16 --epochs 30 --lr 5e-4

# 继续训练
python train.py --config config.yaml --resume D:/.../output/checkpoints/best_model.pth
```

### 4. 推理预测

训练脚本内验证/测试：

```bash
python train.py --config config.yaml --mode validate --checkpoint D:/.../output/checkpoints/best_model.pth
python train.py --config config.yaml --mode test --checkpoint D:/.../output/checkpoints/best_model.pth
```

独立全图预测（推荐使用 `predict.py`）：

```bash
python predict.py --config config.yaml \
  --checkpoint D:/.../output/checkpoints/best_model.pth \
  --predict-image D:/.../new_scene.tif \
  --predict-output-dir D:/.../predict_output
```

说明：
- `predict.py` 会执行密集空间推理并导出主图（预测图、概率图、叠加图、激活图）
- 如果输入影像具备地理参考信息，会同步导出 GeoTIFF 结果

## 使用配置

### 从 YAML 文件加载

```python
from config import Config

# 加载配置
config = Config.from_yaml('config.yaml')

# 访问配置项（支持点号访问）
num_bands = config.get('model.num_bands')
batch_size = config['training']['batch_size']

# 验证配置
config.validate()

# 保存配置
config.save('my_config.yaml')
```

### 命令行参数（train.py）

```bash
# 训练模式
python train.py --config config.yaml --mode train

# 验证模式
python train.py --config config.yaml --mode validate --checkpoint outputs/checkpoints/best_model.pth

# 测试模式
python train.py --config config.yaml --mode test --checkpoint outputs/checkpoints/best_model.pth
```

`predict.py` 关键参数：
- `--predict-image`（必需）: 待预测影像路径
- `--checkpoint`（可选）: 模型权重；不传时会尝试 `data.output_dir/checkpoints/best_model.pth`
- `--predict-output-dir`（可选）: 预测输出目录
- `--gpu`（可选）: GPU 编号

## 模型架构

AG-S²CNN 当前脚本逻辑采用双流多模态架构并面向二分类：

1. **G-Encoder（地面光谱编码器）**: 提取地面实测光谱的深层语义特征，并通过 Spatial Broadcasting 扩展到空间维度
2. **S-Backbone（卫星特征主干）**: 使用 Inception-3D 多尺度结构提取卫星影像的局部和全局特征
3. **AG-Fusion（差分融合模块）**: 计算观测特征与标准特征的差异，引入物理约束
4. **Classifier（二分类头）**: 输出单通道 logit，通过 sigmoid 得到富矿概率

详细架构说明请参见设计文档 `.kiro/specs/ag-s2cnn/design.md`。

## 训练和评估

### 训练流程

1. 数据加载和预处理
2. 模型初始化
3. 训练循环（支持早停机制）
4. 验证和指标计算
5. 模型保存

### 评估指标

- **Overall Accuracy (OA)**: 总体精度
- **Average Accuracy (AA)**: 平均精度
- **Kappa 系数**: Cohen's Kappa
- **F1-Score / Precision / Recall**: 二分类核心指标
- **AUC**: 概率区分能力
- **混淆矩阵**: 分类混淆矩阵

### 可视化

训练完成后会自动生成（输出目录由 `data.output_dir` 指定）：
- `loss_curves.png`：训练/验证损失曲线
- `learning_rate_curve.png`：学习率变化曲线
- `confusion_matrix_test.png`、`confusion_matrix_test_normalized.png`：测试混淆矩阵
- `class_performance_test.png`：类别 Precision/Recall/F1 对比
- `prediction_map_dense.png`：密集空间预测图
- `rich_ore_probability_map.png`：富矿概率热力图
- `feature_activation_map.png`：特征激活响应图
- `ore_potential_overlay.png`：灰度底图 + 高置信暖色叠加图
- `gt_rich_vs_background_probability_histogram.png`：GT 富矿 vs 背景概率分布
- `threshold_recall_precision_curve.png`：阈值-召回/精确率曲线
- `metrics_report.json`：指标与地理元数据摘要
- `config_used.yaml`：本次运行配置快照

主图（预测图、概率图、激活图、叠加图）会优先使用 GeoTIFF 的 `transform + crs` 显示真实地理坐标，并统一为 DMS 坐标轴样式。

结果保存在 `outputs/` 或配置的输出目录中。

## 示例

### 训练示例

```python
# 详见 examples/demo_training.py
from examples.demo_training import train_model

train_model(config_path='config.yaml')
```

### 推理示例

```python
# 详见 examples/demo_inference.py
from examples.demo_inference import predict

predictions = predict(
    model_path='outputs/checkpoints/best_model.pth',
    image_path='data/test_image.npy',
    gsrsl_path='data/gsrsl.npy'
)
```

### 数据预处理示例

```python
# 详见 examples/demo_data_preprocessing.py
from examples.demo_data_preprocessing import preprocess_data

preprocess_data(
    raw_image_path='data/raw_image.tif',
    output_path='data/hyperspectral_image.npy'
)
```

## 测试

运行单元测试：

```bash
pytest tests/ -v
```

运行属性测试：

```bash
pytest tests/ -v -k "property"
```

查看测试覆盖率：

```bash
pytest tests/ --cov=models --cov=utils --cov-report=html
```

## 技术栈

- **深度学习框架**: PyTorch 2.0+
- **编程语言**: Python 3.8+
- **依赖库**: NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Rasterio
- **测试框架**: pytest, hypothesis

## 开发状态

当前版本: 0.1.0 (Alpha)

- [x] 项目结构与基础配置
- [x] 基础层和工具模块
- [x] 地面光谱编码器 (G-Encoder)
- [x] 卫星特征提取主干 (S-Backbone)
- [x] 空地差分融合模块 (AG-Fusion)
- [x] 2D 分类头 (Classifier)
- [x] 主模型集成
- [x] 数据加载与增强
- [x] 损失函数与评估指标
- [x] 训练流水线
- [x] 日志与可视化
- [x] 错误处理与异常管理
- [x] 配置管理与命令行接口

## 文档

- [配置和命令行使用](docs/config_cli_usage.md)
- [错误处理实现](docs/error_handling_implementation.md)
- [损失和指标使用](docs/loss_metrics_usage.md)
- [训练流水线使用](docs/training_pipeline_usage.md)
- [需求文档](.kiro/specs/ag-s2cnn/requirements.md)
- [设计文档](.kiro/specs/ag-s2cnn/design.md)
- [任务列表](.kiro/specs/ag-s2cnn/tasks.md)

## 故障排除

### GPU 内存不足

如果遇到 CUDA OOM 错误，尝试：
- 减小批量大小（`batch_size`）
- 减小邻域大小（`spatial_size`）
- 使用梯度累积

### 维度不匹配

确保：
- 输入数据维度正确（卫星流: `N×1×Bands×S×S`，地面流: `N×1×Bands×1×1`）
- 配置文件中的 `spatial_size` 为正奇数
- `num_bands` 与输入影像波段一致（训练脚本会根据输入数据自动更新）

### 训练不收敛

尝试：
- 调整学习率
- 检查数据归一化
- 增加训练轮数
- 启用数据增强

更多问题请参见 `docs/error_handling_implementation.md`。

## 贡献

欢迎贡献代码、报告问题或提出改进建议。

## 许可证

（待添加）

## 引用

如果您在研究中使用了 AG-S²CNN，请引用：

```
（待添加）
```

## 联系方式

（待添加）
