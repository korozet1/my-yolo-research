from ultralytics import YOLO
import os
# 允许 OpenMP 库重复加载，解决 OMP Error #15
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if __name__ == '__main__':
    # --- 1. 模型加载 ---
    # 如果你是要跑改了代码的“魔改版”，保留下面两行：
    model = YOLO('ultralytics/cfg/models/11/yolo11_p2.yaml')
    model.load('yolo11n.pt')

    # 如果你是跑“原版 Baseline”做对比，只用下面这一行：
    # model = YOLO('yolo11n.pt')

    # --- 2. 训练配置 ---
    results = model.train(
        data='yaml/VOC.yaml',  # 确认一下你的yaml路径是否正确
        project='runs/train',
        name='exp',  # 建议每次改个名字，比如 exp_voc_attention
        image_weights=True,
        # --- 硬件参数 ---
        device=0,
        workers=4,  # 推荐改到 4，速度快很多
        batch=32,  # 5060Ti 跑 n/s 模型其实可以开到 32 或 64，显存没满就往上加

        # --- 训练参数 ---
        epochs=100,
        imgsz=640,
        cache=False,  # 如果内存够大(32G+)，可以设为 True，训练更快

        # --- 策略参数 ---
        close_mosaic=10,  # 推荐：最后10轮关闭Mosaic，提升精度
        optimizer='auto',  # 推荐：自动选择(通常是AdamW)
        patience=50,  # 如果50轮没提升就提前停止，省电
    )