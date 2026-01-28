import os
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from tqdm import tqdm

# ================= 🔧 配置区域 =================
# 1. 路径配置
PATH_FULL = r"E:\my_yolo\ultralytics\data\VOC\labels\train_backup_full"
PATH_LONGTAIL = r"E:\my_yolo\ultralytics\data\VOC\labels\train"

# 2. 实验结果数据 (硬编码你刚才跑出来的结果，确保图表数据绝对准确)
# 格式: 类别: [Baseline_mAP, LongTail_mAP]
MAP_DATA = {
    "aeroplane": [0.904, 0.914], "bicycle": [0.918, 0.923], "bird": [0.825, 0.639],
    "boat": [0.728, 0.571], "bottle": [0.758, 0.244], "bus": [0.905, 0.897],
    "car": [0.930, 0.930], "cat": [0.903, 0.902], "chair": [0.669, 0.682],
    "cow": [0.850, 0.594], "diningtable": [0.809, 0.815], "dog": [0.892, 0.861],
    "horse": [0.930, 0.936], "motorbike": [0.898, 0.899], "person": [0.902, 0.900],
    "pottedplant": [0.603, 0.237], "sheep": [0.816, 0.520], "sofa": [0.801, 0.792],
    "train": [0.909, 0.906], "tvmonitor": [0.825, 0.838]
}

CLASSES = list(MAP_DATA.keys())


# ==============================================

def count_labels(folder_path):
    """统计数量"""
    if not os.path.exists(folder_path): return {}
    print(f"正在扫描: {folder_path}")
    counts = Counter()
    for file in tqdm(os.listdir(folder_path)):
        if not file.endswith('.txt'): continue
        with open(os.path.join(folder_path, file), 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts: counts[CLASSES[int(parts[0])]] += 1
    return counts


def plot_side_by_side(data_list):
    # 准备数据
    labels = [x['name'] for x in data_list]
    c_full = [x['count_full'] for x in data_list]
    c_lt = [x['count_lt'] for x in data_list]
    m_base = [x['map_base'] for x in data_list]
    m_lt = [x['map_lt'] for x in data_list]

    x = np.arange(len(labels))
    width = 0.35  # 柱子宽度

    # ================= 图1: 数据量对比 (Quantity vs Quantity) =================
    fig1, ax1 = plt.subplots(figsize=(15, 6))
    rects1 = ax1.bar(x - width / 2, c_full, width, label='Full Dataset (Original)', color='#3498db')  # 蓝
    rects2 = ax1.bar(x + width / 2, c_lt, width, label='Long-Tail Dataset (Broken)', color='#e74c3c')  # 红

    ax1.set_ylabel('Number of Instances (Log Scale)', fontsize=12, fontweight='bold')
    ax1.set_title('Data Quantity Comparison: Full vs. Long-Tail', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.legend()
    ax1.set_yscale('log')  # 关键：对数坐标，否则羊的柱子看不见
    ax1.grid(axis='y', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig('comparison_quantity.png', dpi=300)
    print("✅ 图1已保存: comparison_quantity.png (数据量对比)")

    # ================= 图2: mAP对比 (Performance vs Performance) =================
    fig2, ax2 = plt.subplots(figsize=(15, 6))
    rects3 = ax2.bar(x - width / 2, m_base, width, label='Baseline mAP (Full Data)', color='#2ecc71')  # 绿
    rects4 = ax2.bar(x + width / 2, m_lt, width, label='Current mAP (Long-Tail Data)', color='#f39c12')  # 橙

    ax2.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
    ax2.set_title('Performance Comparison: Baseline vs. Long-Tail', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.legend()
    ax2.set_ylim(0, 1.1)
    ax2.grid(axis='y', linestyle='--', alpha=0.3)

    # 在柱子上标数值（仅针对跌幅大的类别）
    for i, (mb, ml) in enumerate(zip(m_base, m_lt)):
        if (mb - ml) > 0.1:  # 只有跌幅超过10%才标注，避免太乱
            ax2.text(x[i] + width / 2, ml + 0.02, f'-{int((mb - ml) * 100)}%',
                     ha='center', va='bottom', color='red', fontweight='bold', fontsize=9)

    plt.tight_layout()
    plt.savefig('comparison_map.png', dpi=300)
    print("✅ 图2已保存: comparison_map.png (mAP对比)")
    plt.show()


def main():
    # 1. 统计
    c_full = count_labels(PATH_FULL)
    c_lt = count_labels(PATH_LONGTAIL)

    # 2. 整合并排序
    data = []
    for cls in CLASSES:
        data.append({
            'name': cls,
            'count_full': c_full.get(cls, 0),
            'count_lt': c_lt.get(cls, 0),
            'map_base': MAP_DATA[cls][0],
            'map_lt': MAP_DATA[cls][1]
        })

    # 按长尾样本数排序，这样最惨的会在最右边
    data.sort(key=lambda x: x['count_lt'], reverse=True)

    # 3. 画图
    plot_side_by_side(data)


if __name__ == '__main__':
    main()