import os
import random
import shutil
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import Counter

# ================= 🔧 配置区域 (根据你的情况修改) =================
# 1. 你的训练集标签路径
LABEL_DIR = r"E:\my_yolo\ultralytics\data\VOC\labels\train"
# 2. 备份路径 (脚本会自动创建，防止误删)
BACKUP_DIR = r"E:\my_yolo\ultralytics\data\VOC\labels\train_backup_full"

# 3. 定义 VOC 的 20 个类别 (顺序必须对！)
CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# 4. 定义长尾策略： {类别ID: 保留比例}
# 没写的类别默认保留 100% (Head Classes)
# 我们把 羊(16), 瓶子(4), 盆栽(15), 牛(9) 做成尾部类别
KEEP_RATIO = {
    16: 0.05,  # Sheep: 砍掉 95%，只留 5% (模拟极度稀缺)
    4: 0.05,  # Bottle: 只留 5%
    15: 0.10,  # Pottedplant: 只留 10%
    9: 0.10,  # Cow: 只留 10%
    3: 0.20,  # Boat: 只留 20%
    2: 0.20,  # Bird: 只留 20%
}


# ==============================================================

def plot_distribution(counts, title, filename):
    """画长尾分布直方图"""
    # 按数量降序排列，这样长尾效果最明显
    sorted_data = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    labels = [CLASSES[k] for k, v in sorted_data]
    values = [v for k, v in sorted_data]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(labels, values, color='#3498db', edgecolor='black')

    # 标记出尾部类别 (红色)
    tail_indices = [k for k in KEEP_RATIO.keys()]
    for bar, label_idx in zip(bars, [k for k, v in sorted_data]):
        if label_idx in tail_indices:
            bar.set_color('#e74c3c')  # 红色
            bar.set_edgecolor('black')

    plt.xticks(rotation=45, ha='right')
    plt.title(title, fontsize=14)
    plt.ylabel('Number of Instances', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"📊 分布图已保存: {filename}")
    plt.close()


def make_long_tail():
    print("🚀 开始制作长尾数据集...")

    # --- 1. 备份数据 ---
    if not os.path.exists(BACKUP_DIR):
        print(f"📦 正在全量备份原始标签到: {BACKUP_DIR} ...")
        shutil.copytree(LABEL_DIR, BACKUP_DIR)
        print("✅ 备份完成！")
    else:
        print("✅ 检测到备份已存在，跳过备份。")
        # 强制用备份覆盖回来，确保每次运行都是从满血版开始切
        print("🔄 正在从备份恢复原始数据，确保实验环境纯净...")
        shutil.rmtree(LABEL_DIR)
        shutil.copytree(BACKUP_DIR, LABEL_DIR)

    # --- 2. 扫描并统计初始分布 ---
    txt_files = [f for f in os.listdir(LABEL_DIR) if f.endswith('.txt')]
    print(f"📄 扫描文件: {len(txt_files)} 个")

    initial_counts = Counter()
    final_counts = Counter()

    print("✂️ 正在执行删减操作...")
    for txt_file in tqdm(txt_files):
        file_path = os.path.join(LABEL_DIR, txt_file)

        with open(file_path, 'r') as f:
            lines = f.readlines()

        new_lines = []
        file_modified = False

        for line in lines:
            parts = line.strip().split()
            if not parts: continue
            cls_id = int(parts[0])

            # 统计原始数量
            initial_counts[cls_id] += 1

            # 核心逻辑：决定是否保留
            keep = True
            if cls_id in KEEP_RATIO:
                if random.random() > KEEP_RATIO[cls_id]:
                    keep = False  # 删掉！
                    file_modified = True

            if keep:
                new_lines.append(line)
                final_counts[cls_id] += 1

        # 如果文件被修改了，写回硬盘
        if file_modified:
            with open(file_path, 'w') as f:
                f.writelines(new_lines)

    # --- 3. 画图 ---
    print("\n📈 正在生成数据分布对比图...")
    plot_distribution(initial_counts, "Original VOC Distribution (Balanced)", "dist_original.png")
    plot_distribution(final_counts, "Long-Tail VOC Distribution (Your Experiment)", "dist_longtail.png")

    print("=" * 40)
    print(f"💀 长尾制造完成！")
    print(f"✅ 生成了两个文件：")
    print(f"   1. dist_original.png (原始分布)")
    print(f"   2. dist_longtail.png (你现在的长尾分布 -> 放论文里！)")
    print("=" * 40)


if __name__ == '__main__':
    make_long_tail()