import os
import glob
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# ================= 配置区域 =================
# 1. 设置你的标签文件夹路径 (根据你的日志，应该是这个)
# 注意：我们通常统计训练集 (train) 的分布，因为它决定了模型的梯度
LABEL_DIR = r"E:\my_yolo\ultralytics\data\VOC\labels\train"

# 2. 定义 VOC 类别名称 (顺序必须与 yaml 文件一致)
CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


# ===========================================

def count_labels(label_dir, class_names):
    print(f"📂 正在扫描标签目录: {label_dir} ...")

    # 获取所有 .txt 文件
    txt_files = glob.glob(os.path.join(label_dir, "**/*.txt"), recursive=True)
    if not txt_files:
        print(f"❌ 错误: 在 {label_dir} 下没找到 .txt 文件，请检查路径！")
        return

    print(f"📄 共找到 {len(txt_files)} 个标签文件。正在统计...")

    # 计数器
    cls_counter = Counter()
    total_objects = 0

    # 遍历读取
    for txt_file in txt_files:
        with open(txt_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 1:
                    cls_id = int(parts[0])
                    cls_counter[cls_id] += 1
                    total_objects += 1

    # === 生成统计报告 ===
    print("\n" + "=" * 40)
    print("📊 数据集类别分布统计 (VOC)")
    print("=" * 40)
    print(f"{'Class Name':<15} | {'ID':<3} | {'Count':<8} | {'Ratio':<6}")
    print("-" * 40)

    # 排序：按数量从多到少 (方便看长尾)
    sorted_counts = sorted(cls_counter.items(), key=lambda item: item[1], reverse=True)

    data_for_plot = []

    # 记录最大和最小类，用于算比例
    max_count = 0
    min_count = float('inf')
    max_name = ""
    min_name = ""

    for cls_id, count in sorted_counts:
        name = class_names[cls_id] if cls_id < len(class_names) else f"Unknown-{cls_id}"
        ratio = (count / total_objects) * 100
        print(f"{name:<15} | {cls_id:<3} | {count:<8} | {ratio:.2f}%")

        data_for_plot.append((name, count))

        if count > max_count:
            max_count = count
            max_name = name
        if count < min_count and count > 0:  # 排除0样本
            min_count = count
            min_name = name

    print("=" * 40)
    print(f"📈 总目标数: {total_objects}")

    # 计算不平衡比例 (Imbalance Ratio)
    if min_count > 0:
        imbalance_ratio = max_count / min_count
        print(f"⚠️ 头部类别 ({max_name}): {max_count}")
        print(f"⚠️ 尾部类别 ({min_name}): {min_count}")
        print(f"🔥 类别不平衡比例 (Imbalance Ratio): {imbalance_ratio:.1f} : 1")
    else:
        print("⚠️ 警告: 存在样本数为 0 的类别，无法计算不平衡比例。")

    return data_for_plot


def plot_distribution(data):
    """画一张比 YOLO 默认更清楚的长尾分布图，用于写论文"""
    if not data:
        return

    names, counts = zip(*data)

    plt.figure(figsize=(12, 6))
    # 设置风格
    sns.set_style("whitegrid")

    # 区分颜色：头部(前3)用蓝色，尾部(后5)用红色，中间用灰色
    colors = ['#4c72b0'] * len(names)  # 默认蓝
    for i in range(len(names)):
        if i >= len(names) - 6:  # 最后6个 (瓶子、羊等)
            colors[i] = '#c44e52'  # 红

    bars = plt.bar(names, counts, color=colors, edgecolor='black', alpha=0.8)

    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.ylabel('Number of Instances', fontsize=12)
    plt.title('Long-Tailed Distribution of Training Data', fontsize=14)

    # 在柱子上标数字
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 50, int(yval),
                 ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('long_tail_statistics.png', dpi=300)
    print("\n✅ 统计图已保存为: long_tail_statistics.png (可直接贴进论文)")
    plt.show()


if __name__ == "__main__":
    data = count_labels(LABEL_DIR, CLASSES)
    plot_distribution(data)