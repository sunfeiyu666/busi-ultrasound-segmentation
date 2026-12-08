# BUSI 乳腺超声病灶分割

这是一个计算机视觉课程项目。在固定的 BUSI 数据划分上比较 Otsu、U-Net、CLAHE + U-Net 和 Attention U-Net，并提供本地 Gradio 演示。

## 正式测试结果

病灶 Dice 和 IoU 按 94 张有病灶图像计算。20 张正常图中，预测出任意前景即记为误报。

| 方法 | 病灶 Dice | 病灶 IoU | 正常图误报 | 病灶完全漏分 |
|---|---:|---:|---:|---:|
| E1 Otsu | 0.201 | 0.128 | 20/20 | 0/94 |
| E2 U-Net | 0.614 | **0.508** | 15/20 | 8/94 |
| E3 CLAHE + U-Net | **0.617** | 0.497 | 19/20 | 2/94 |
| E4 Attention U-Net | 0.571 | 0.462 | **6/20** | 11/94 |

原图 U-Net 用作演示默认方法。CLAHE 减少了完全漏分，注意力版减少了正常图误报。BCE + Dice 和分辨率只在补充验证中比较。[完整实验报告](docs/REPORT.md) · [结构化测试指标](results/test_metrics.csv)

## 目录结构

```text
busi/          数据准备、训练、评估和演示代码
data/          固定划分清单和数据统计
docs/          四人分工、计划和实验报告
results/       测试结果及补充验证汇总
Dataset_BUSI/  本地原始图像和划分后的数据
runs/          本地权重、逐轮记录和预测图
local/         本地原始资料归档
```

## 快速开始

在仓库根目录打开已初始化 Conda 的终端。首次运行时创建环境，后续直接激活即可。以下配置使用 Python 3.12 和 PyTorch CPU 版。

```powershell
conda env create -f environment.yml --prefix ./.conda/busi-cv
conda activate ./.conda/busi-cv
python -m pip check
```

### 准备数据

从原论文的数据下载入口获取完整版 BUSI。将解压后的 `Dataset_BUSI_with_GT` 放到 `Dataset_BUSI/` 下，保留 `benign`、`malignant` 和 `normal` 三个子目录。[BUSI 原论文和数据入口](https://doi.org/10.1016/j.dib.2019.104863)

```powershell
python -m busi.prepare_data
python -m busi.experiment audit
```

数据准备命令会根据仓库清单生成 `Dataset_BUSI/splits`，合并同一图像的多张掩码，并恢复 533 张训练图、114 张验证图和 114 张测试图。如果本机已有这一划分，直接运行核查命令即可。清单记录了排除样本和已核对的重复组。[划分清单](data/split_manifest.csv)

### 训练和评估

```powershell
python -m busi.experiment train E2
python -m busi.experiment train E3
python -m busi.experiment train E4
python -m busi.experiment evaluate
```

三个模型共用 128×128 输入、30 轮和固定随机种子。最佳权重按验证集 Dice 保存到 `runs/busi_experiment/E2`、`E3` 和 `E4`。测试入口先核对配置，再在 `runs/busi_experiment/test` 下生成汇总、逐图指标和对照图。重新生成同名实验可在新的工作副本中执行。

### 启动演示

完成 E2–E4 训练后运行：

```powershell
python -m busi.demo
```
![演示截图](images/demo.png)

打开终端显示的本地地址，选择 BUSI 验证样本或上传图像，再选择算法。带标注样本显示人工轮廓、预测区域、Dice 和 IoU。演示仅用于课程展示。

### 补充验证

```powershell
python -m busi.train --device cpu --epochs 30 --size 128 --loss bce-dice --output runs/busi_improvement/bce_dice
python -m busi.train --device cpu --epochs 30 --size 192 --loss bce-dice --output runs/busi_improvement/bce_dice_192
python -m busi.validation
python -m busi.resolution
```

补充验证比较损失函数、阈值和图像分辨率。[阈值与后处理结果](results/validation_summary.json) · [分辨率对照](results/resolution_summary.json)

### 复现选题分析中的补充交付

先完成 E2–E4 和上面的 128×128 BCE + Dice 训练，该权重对应 E5。E6 使用 CLAHE、Attention U-Net 和 BCE + Dice。E7 与 M1 分别与 E2 比较双边滤波和中值滤波。

```powershell
python -m busi.closeout data-summary
python -m busi.closeout train E6
python -m busi.closeout train E7
python -m busi.closeout train M1
python -m busi.closeout thresholds
python -m busi.closeout evaluate
```

训练记录、阈值结果和数据预览写入 `runs/busi_closeout/`。同一测试划分上的补充评估写入 `runs/busi_closeout/assessment/`，记录逐图指标、参数量和 CPU 推理时间。演示检测到 E5 和 E6 的权重后，会提供对应选项。

四人分工、交付内容及完成状态见 [项目计划](docs/PROJECT_PLAN.md)。
