# 🚀 YOLO-LongTail: Object Detection with Custom Varifocal Loss

本项目基于 **YOLO11** 框架进行深度定制，专门解决目标检测中的**长尾分布（Long-Tail Distribution）**问题。通过引入改良的 **Varifocal Loss**、**图像加权重采样**以及**注意力机制**，显著提升了模型对边缘类别（Minority Classes）的检测性能。

---

## 🔬 研究核心：长尾效应解决方案

在实际场景中，数据集往往呈现长尾分布，导致模型在常见类别（Head classes）表现过拟合，而在稀疏类别（Tail classes）表现糟糕。 本仓库实现了以下改进：

### 1. 损失函数优化 (Loss Function)
* **MyVarifocal Loss**: 针对长尾分布设计的改进型 Varifocal Loss，通过动态调节正负样本权重，缓解类别不平衡问题。
* **Focal Loss Comparison**: 提供了 `train-long-FocalLoss.py` 作为消融实验对比基准。

### 2. 训练策略
* **Image Weights**: 引入图像级别加权，增加尾部类别样本的采样频率。
* **Attention Mechanism**: 集成 CBAM 等注意力机制（见 `yolo11_cbam.yaml`），提升特征提取能力。

### 3. 数据分析工具
* **统计分析**: `long_tail_statistics.png` 展示了数据集的原始分布情况。
* **复杂性评估**: 通过 `class_complexity.txt` 分析不同类别的检测难度。

---

## 📊 实验记录 (Experiments)

仓库中保留了完整的消融实验结果（共计 670 个核心文件），涵盖了多种配置组合：

| 实验文件夹 | 核心配置 |
| :--- | :--- |
| `exp_Baseline_Full_Data` | 原始数据集 + 默认 Loss |
| `exp_MyVarifocalLoss` | 改良 Varifocal Loss |
| `exp_MyVarifocalLoss+image_weights` | Loss + 图像重采样 |
| `exp_MyVarifocalLoss+image_weights+Attention` | 全功能版本（包含注意力机制） |

---

## 🛠️ 环境准备与快速开始

### 1. 安装环境
```bash
pip install ultralytics
