import os
from collections import Counter
from tqdm import tqdm

# 你的训练集路径
LABEL_DIR = r"E:\my_yolo\ultralytics\data\VOC\labels\train"

# 只需要看这几个关键类别
TARGET_CLASSES = {
    6: "Car (车 - 没删)",
    14: "Person (人 - 没删)",
    16: "Sheep (羊 - 应该被删了95%)",
    4: "Bottle (瓶子 - 应该被删了95%)"
}


def check_count():
    print(f"🕵️‍♀️ 正在通过文件系统核查 {LABEL_DIR} ...")
    files = [f for f in os.listdir(LABEL_DIR) if f.endswith('.txt')]

    counts = Counter()

    for file in tqdm(files):
        with open(os.path.join(LABEL_DIR, file), 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    counts[cls_id] += 1

    print("\n" + "=" * 30)
    print("📊 实时统计结果 (Real-time Audit)")
    print("=" * 30)

    for cls_id, name in TARGET_CLASSES.items():
        count = counts[cls_id]
        print(f"🏷️  类别 {cls_id} [{name}]: 目前剩余 {count} 个实例")

        # 自动判断逻辑
        if cls_id in [16, 4]:  # 羊和瓶子
            if count < 100:
                print(f"   ✅ 成功！数量极少，长尾制造成功。")
            else:
                print(f"   ❌ 失败！数量依然很多，删除未生效！")
        else:
            if count > 1000:
                print(f"   ✅ 正常。头部类别保持丰富。")


if __name__ == '__main__':
    check_count()