import os
import cv2
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO
import shutil
# ================= 🔧 配置区域 (请仔细修改路径) =================
# 1. 验证集图片文件夹
VAL_IMG_DIR = r"E:\my_yolo\ultralytics\data\VOC\images\val"

# 2. 定义你要对比的 4 个模型 (名字: 路径)
# 建议顺序：Baseline -> Loss改进 -> 失败对照(或M1上限) -> Ours
MODELS_CONFIG = {
    "(a)exp_Baseline_Full_Data (m1)": r"E:\my_yolo\ultralytics\exp_Baseline_Full_Data\train\exp\weights\best.pt",

    "(b)exp_VOC_LongTail_Broken (M2)": r"E:\my_yolo\ultralytics\exp_VOC_LongTail_Broken\train\exp_VOC_LongTail_Broken\weights\best.pt",

    # 这里可以放 M4(注意力) 或者 M1(全量上限)，看你想讲什么故事
    "(c)exp_MyVarifocalLoss+image_weights-v3 (M3)": r"E:\my_yolo\ultralytics\exp_MyVarifocalLoss+image_weights-v3\train\exp\weights\best.pt",

    "(d)exp_MyVarifocalLoss+image_weights-v3-nnhead+detect4 (m4)": r"E:\my_yolo\ultralytics\exp_MyVarifocalLoss+image_weights-v3-nnhead+detect4\train\exp\weights\best.pt"
}

# 3. 你想找的目标类别ID (4: Bottle, 16: Sheep)
TARGET_CLASSES = [16]

# 4. 预测置信度阈值 (稍微低点，让Baseline也能显出点框，方便对比)
CONF_THRES = 0.25


# ==============================================================

def plot_four_models():
    # 1. 加载所有模型
    print("🚀 正在加载模型，请稍候...")
    loaded_models = {}
    for name, path in MODELS_CONFIG.items():
        if not os.path.exists(path):
            print(f"❌ 警告：找不到权重文件 {path}，跳过此模型。")
            continue
        try:
            loaded_models[name] = YOLO(path)
            print(f"   ✅ 成功加载: {name}")
        except Exception as e:
            print(f"   ❌ 加载失败 {name}: {e}")

    if not loaded_models:
        print("❌ 错误：没有任何模型被加载！请检查路径。")
        return

    # 2. 准备保存目录
    save_dir = "paper_visuals_multi-16"
    if os.path.exists(save_dir): shutil.rmtree(save_dir)  # 清空旧图，防止混淆
    os.makedirs(save_dir)

    # 3. 筛选图片
    images = [f for f in os.listdir(VAL_IMG_DIR) if f.endswith(('.jpg', '.png'))]
    random.shuffle(images)

    print(f"🔍 开始在 {len(images)} 张图片中搜索目标...")
    count = 0

    # 🔥🔥🔥【修复核心】自动选最后一个加载的模型作为 Ref (通常是 Ours) 🔥🔥🔥
    ref_name = list(loaded_models.keys())[-1]
    ref_model = loaded_models[ref_name]
    print(f"👉 使用 [{ref_name}] 作为筛选参考模型")

    for img_name in images:
        if count >= 100: break  # 生成 5 组图就够了

        img_path = os.path.join(VAL_IMG_DIR, img_name)

        # 预检：是否有目标
        results = ref_model(img_path, verbose=False, conf=0.1)
        has_target = False
        for box in results[0].boxes:
            if int(box.cls) in TARGET_CLASSES:
                has_target = True
                break

        if has_target:
            print(f"📸 正在生成对比组图 ({count + 1}/100): {img_name} ...")

            # 创建画布：自动计算行数列数（适应模型数量）
            num_models = len(loaded_models)
            cols = 2
            rows = (num_models + 1) // 2

            fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows))
            axes = axes.flatten()

            for idx, (name, model) in enumerate(loaded_models.items()):
                # 推理
                res = model(img_path, conf=CONF_THRES, verbose=False,classes=TARGET_CLASSES)

                # 获取画了框的图 (BGR -> RGB)
                res_plotted = res[0].plot()
                img_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

                # 画图
                axes[idx].imshow(img_rgb)
                axes[idx].set_title(name, fontsize=14, fontweight='bold', y=-0.15)
                axes[idx].axis('off')

                # 如果模型是奇数个，把多余的子图隐藏
            for i in range(len(loaded_models), len(axes)):
                axes[i].axis('off')

            plt.tight_layout()

            # 保存
            save_path = os.path.join(save_dir, f"compare_{img_name}")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()  # 释放内存

            count += 1

    print("=" * 40)
    print(f"✅ 对比大图已生成在 '{save_dir}' 文件夹！")
    print("=" * 40)


if __name__ == "__main__":
    plot_four_models()