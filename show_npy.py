import numpy as np
import os

# 你的文件路径
file_path = 'class_complexity.npy'

if os.path.exists(file_path):
    # 1. 加载数据
    data = np.load(file_path, allow_pickle=True).item()

    print(f"✅ 成功加载文件！共包含 {len(data)} 个类别的分数。\n")

    # 2. 打印前 20 个类别的详细数据
    print(f"{'Class ID':<10} | {'Score (LogDet)':<15} | {'Status'}")
    print("-" * 40)

    scores = []
    for cls_id, score in sorted(data.items()):
        scores.append(score)
        # 简单判断一下分数状态
        status = "Normal"
        if score == 0.0: status = "Zero (Sample too few?)"
        if score <= -10.0: status = "Low/Error"

        if cls_id < 20:  # 只打印前20个，避免刷屏
            print(f"{cls_id:<10} | {score:<15.4f} | {status}")

    # 3. 打印统计信息（用来检查数据是否正常）
    scores = np.array(scores)
    print("-" * 40)
    print(f"【统计摘要】")
    print(f"最大值 (Max): {scores.max():.4f}")
    print(f"最小值 (Min): {scores.min():.4f}")
    print(f"平均值 (Mean): {scores.mean():.4f}")

    if scores.max() == 0 and scores.min() == 0:
        print("\n⚠️ 警告：所有分数都是 0！可能是特征提取失败，或者样本数太少。")
    else:
        print("\n✅ 数据看起来很健康！可以直接用到 Loss 里了。")

else:
    print(f"❌ 找不到文件: {file_path}")