import torch
import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
from ultralytics.data.utils import check_det_dataset
from tqdm import tqdm
import sys
import os

# --- 【防崩溃补丁 1】解决 OpenMP 冲突报错 ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ================= 配置部分 =================
model_path = 'exp_MyVarifocalLoss+image_weights-v3-nnhead+detect4/train/exp/weights/best.pt'  # 你的模型权重
data_yaml = 'yaml/voc.yaml'  # 你的数据集配置
num_classes = 20  # VOC是20类
batch_size = 16
max_samples = 1000  # 每个类最多采样的样本数
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ================= 1. 定义钩子获取特征 =================
features_buffer = {}


def get_feature_hook(name):
    def hook(model, input, output):
        features_buffer[name] = output

    return hook


# ================= 辅助：手动构建训练集 Dataloader =================
def build_custom_dataloader(yolo_model_obj, data_yaml_path, batch):
    """
    修复版：
    1. 强制 workers=0 (单进程)，解决 Windows 下 DataLoader worker exited unexpectedly 问题。
    2. rank=-1 单进程模式。
    """
    print(f"正在初始化 Dataloader，使用配置: {data_yaml_path}")

    # 1. 解析数据配置
    try:
        data_cfg = check_det_dataset(data_yaml_path)
    except Exception as e:
        print(f"解析数据集 yaml 失败: {e}")
        raise e

    # 2. 获取配置
    cfg = get_cfg(DEFAULT_CFG)
    cfg.data = data_yaml_path
    cfg.mode = 'train'
    cfg.batch = batch

    # --- 【防崩溃补丁 2】强制单进程加载数据 ---
    # Windows 下多进程(workers>0)极易崩溃，设置为0表示在主进程中加载，极其稳定
    cfg.workers = 0

    # 给 cfg.model 传字符串，满足初始化检查
    if hasattr(yolo_model_obj, 'ckpt_path') and yolo_model_obj.ckpt_path:
        cfg.model = str(yolo_model_obj.ckpt_path)
    else:
        cfg.model = model_path

    # 3. 实例化 Trainer
    trainer = DetectionTrainer(overrides=vars(cfg))

    # 注入活体模型对象
    trainer.model = yolo_model_obj.model

    # 4. 获取 Dataloader (rank=-1)
    dataloader = trainer.get_dataloader(data_cfg['train'], batch_size=batch, rank=-1, mode='train')

    return dataloader


# ================= 2. 核心计算脚本 =================
def calculate_category_complexity():
    # 1. 加载模型
    try:
        print(f"正在加载模型: {model_path} ...")
        model = YOLO(model_path)
        model.to(device)
    except Exception as e:
        print(f"加载模型失败: {e}")
        return

    # 2. 注册 Hook
    try:
        head = model.model.model[-1]
    except Exception:
        print("错误：无法获取模型最后一层。")
        return

    hooks = []
    if not hasattr(head, 'cv3'):
        print("错误：未找到 Head.cv3 层。")
        return

    print(f"成功定位 Head 层，Strides: {head.stride}")
    for i, layer in enumerate(head.cv3):
        stride_val = head.stride[i].item() if hasattr(head.stride, 'item') else head.stride[i]
        h = layer.register_forward_hook(get_feature_hook(f'stride_{stride_val}'))
        hooks.append(h)

    # 3. 构建 Dataloader
    try:
        dataloader = build_custom_dataloader(model, data_yaml, batch_size)
    except Exception as e:
        print(f"\n构建 Dataloader 失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 4. 提取特征
    class_features = {c: [] for c in range(num_classes)}

    print("\n开始提取特征 (单进程模式，请耐心等待)...")
    model.eval()

    sample_count = 0

    with torch.no_grad():
        for batch in tqdm(dataloader):
            imgs = batch['img'].to(device).float() / 255.0

            # 前向传播
            _ = model(imgs)

            batch_idx = batch['batch_idx'].to(device)
            cls_ids = batch['cls'].to(device).long()
            bboxes = batch['bboxes'].to(device)

            batch_size_curr = imgs.shape[0]

            for i in range(batch_size_curr):
                mask = (batch_idx == i)
                if not mask.any(): continue

                gt_cls = cls_ids[mask].cpu().numpy()
                gt_bboxes = bboxes[mask].cpu().numpy()

                for box, cls_id in zip(gt_bboxes, gt_cls):
                    # 【修复 DeprecationWarning】安全转换为 Python int
                    cls_id = int(cls_id.item()) if hasattr(cls_id, 'item') else int(cls_id)

                    if cls_id >= num_classes: continue
                    if max_samples and len(class_features.get(cls_id, [])) >= max_samples:
                        continue

                    cx, cy = box[0], box[1]

                    # 默认取 stride 16 (P4)
                    stride_key = 'stride_16.0'
                    if stride_key not in features_buffer: stride_key = 'stride_16'
                    if stride_key not in features_buffer: continue

                    feat_map = features_buffer[stride_key][i]
                    _, f_h, f_w = feat_map.shape

                    # 坐标映射
                    if cx <= 1.0:
                        grid_x = int(cx * f_w)
                        grid_y = int(cy * f_h)
                    else:
                        grid_x = int(cx / 16.0)
                        grid_y = int(cy / 16.0)

                    if 0 <= grid_x < f_w and 0 <= grid_y < f_h:
                        vector = feat_map[:, grid_y, grid_x].cpu().numpy()
                        class_features[cls_id].append(vector)
                        sample_count += 1

    # 5. 移除 Hooks
    for h in hooks: h.remove()

    # 6. 计算复杂度分数
    print(f"\n特征提取结束，共提取 {sample_count} 个样本。开始计算复杂度分数...")
    complexity_scores = {}
    valid_count = 0

    for c in range(num_classes):
        vectors = np.array(class_features[c])

        if len(vectors) < 5:
            complexity_scores[c] = 0.0
            continue

        try:
            cov_matrix = np.cov(vectors, rowvar=False)
            epsilon = 1e-4
            cov_matrix += np.eye(cov_matrix.shape[0]) * epsilon
            sign, logdet = np.linalg.slogdet(cov_matrix)

            if sign <= 0:
                complexity_scores[c] = -10.0
            else:
                complexity_scores[c] = logdet
            valid_count += 1
        except Exception:
            complexity_scores[c] = 0.0

    print(f"\n计算完成！有效计算了 {valid_count}/{num_classes} 个类别。")

    # ================= 7. 输出 TXT 结果 (新增) =================
    txt_save_name = 'class_complexity.txt'

    # 尝试获取类别名称映射
    names_map = model.names if hasattr(model, 'names') else {}

    print(f"正在保存结果到 {txt_save_name} ...")

    # 按复杂度从低到高排序 (越低越难/越稀缺)
    sorted_scores = sorted(complexity_scores.items(), key=lambda x: x[1])

    with open(txt_save_name, 'w', encoding='utf-8') as f:
        # 写表头
        header = f"{'Class ID':<10} | {'Class Name':<20} | {'Complexity Score':<15}\n"
        f.write(header)
        f.write("-" * 50 + "\n")

        for cls_id, score in sorted_scores:
            cls_name = names_map.get(cls_id, f"Class_{cls_id}")
            line = f"{cls_id:<10} | {cls_name:<20} | {score:.6f}\n"
            f.write(line)
            # 同时打印一部分到控制台方便看
            if len(sorted_scores) <= 20 or cls_id in [4, 16]:  # 重点打印瓶子和羊
                print(line.strip())

    print(f"\n✅ 成功！TXT 文件已生成: {os.path.abspath(txt_save_name)}")


if __name__ == '__main__':
    # 即使是单进程，保留这行也是好习惯
    torch.multiprocessing.set_start_method('spawn', force=True)
    calculate_category_complexity()