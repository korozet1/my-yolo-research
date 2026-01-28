import torch
import torch.nn as nn
import torch.nn.functional as F


# ================= 1. Loss 类定义 =================
class MyVarifocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='none', class_weights=None):
        """
        支持类别敏感学习 (CSL) 的 Varifocal Loss
        """
        super(MyVarifocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

        # 将权重保存下来
        if class_weights is not None:
            # 注意：这里我们只转为 tensor，不指定 device，等到 forward 时再动态决定
            self.class_weights = torch.tensor(class_weights).float()
        else:
            self.class_weights = None

    def forward(self, pred, target):
        pred_prob = pred.sigmoid()
        target = target.type_as(pred)

        # 生成正负样本掩码
        pos_mask = (target > 0).float()
        neg_mask = (target == 0).float()

        # 负样本权重 (背景)
        neg_weight = self.alpha * (pred_prob.pow(self.gamma))

        # 正样本权重 (前景)
        pos_weight = target

        # ---------------------------------------------------
        # [核心修复] 注入类别敏感权重 + 自动设备搬运
        # ---------------------------------------------------
        if self.class_weights is not None:
            # 【关键一步】检测 pred 在哪个设备(GPU)，就把权重也挪到哪个设备
            if self.class_weights.device != pred.device:
                self.class_weights = self.class_weights.to(pred.device)

            # 自动广播乘法：[B, A, C] * [C]
            pos_weight = pos_weight * self.class_weights

        # 组合最终权重
        weight = pos_weight * pos_mask + neg_weight * neg_mask

        # 计算 Loss
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        final_loss = loss * weight

        if self.reduction == 'mean':
            return final_loss.mean()
        elif self.reduction == 'sum':
            return final_loss.sum()
        else:
            return final_loss


# ================= 2. 配置函数 (V3: 覆盖所有6个长尾类) =================
def get_longtail_loss():
    """
    调整策略 V3 (全面覆盖版):
    根据数据分布图，覆盖全部 6 个红色长尾类别。
    权重分配原则：样本越少(柱子越矮)，权重越大。
    """
    print("🔥 [My Experiment V3] 加载全量长尾权重 (6 Classes)...")

    # 1. 初始化 (默认 1.0)
    voc_weights = [1.0] * 20

    # 2. 根据分布图配置权重 (Inverse Frequency 思想)

    # --- 第一梯队 (极度稀缺) ---
    voc_weights[16] = 25.0  # Sheep (最矮) - 保持最高关注
    voc_weights[9] = 20.0  # Cow   (次矮)
    voc_weights[4] = 20.0  # Bottle (很矮且小) - 提升权重对抗小目标难点

    # --- 第二梯队 (稀缺) ---
    voc_weights[15] = 15.0  # Pottedplant - 之前是12，稍微加强一点

    # --- 第三梯队 (中度稀缺 - 新增) ---
    # 这两个之前没管，现在给它们加上 "保护罩"
    voc_weights[3] = 8.0  # Boat (船) - 给个 8 倍权重
    voc_weights[2] = 5.0  # Bird (鸟) - 给个 5 倍权重

    # 打印确认
    print(f"   -> Top 3 Weights: Sheep({voc_weights[16]}), Cow({voc_weights[9]}), Bottle({voc_weights[4]})")
    print(f"   -> New Members: Boat({voc_weights[3]}), Bird({voc_weights[2]})")

    # 3. 实例化
    return MyVarifocalLoss(
        alpha=0.75,
        gamma=2.0,
        class_weights=voc_weights
    )


def bbox_wiou(box1, box2, xywh=True):
    """
    Wise-IoU v3 implementation specifically for YOLOv11.
    Args:
        box1: pred_bboxes
        box2: target_bboxes
        xywh: boolean, True if inputs are xywh, False if xyxy
    """
    # 1. 统一转成 xyxy 格式
    if xywh:
        b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
        b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
        b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
        b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]

    # 2. 计算标准 IoU
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + 1e-16
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + 1e-16
    union = w1 * h1 + w2 * h2 - inter + 1e-16
    iou = inter / union

    # 3. WIoU v1 (Distance Attention)
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)  # 最小包围框宽
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)  # 最小包围框高
    c2 = cw ** 2 + ch ** 2 + 1e-16  # 对角线平方

    # 中心点距离平方
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
            (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4

    # 距离注意力 R_WIoU
    dist = torch.exp(rho2 / c2)

    # 4. WIoU v3 (Dynamic Focusing Mechanism)
    # 这一步是为了让梯度对高质量和低质量样本动态调整
    loss_iou = 1 - iou
    loss_wiou_v1 = dist * loss_iou  # WIoU v1 Loss

    # 离群度 (Outlierness) - 加上 detach 防止梯度回传干扰
    beta = loss_iou.detach() / loss_wiou_v1.detach()

    # 动态非单调聚焦系数 (r) - 这里的参数 alpha=1.9, delta=3 是作者推荐的
    alpha, delta = 1.9, 3.0
    r = beta / (delta * torch.pow(alpha, beta - delta))

    # 返回 "Effective IoU"
    # 因为 YOLO 的 loss 计算通常是 loss = 1.0 - iou_score
    # 我们这里构造一个返回值，使得 1.0 - return_value = 真正的 WIoU Loss
    return 1 - (r * dist * loss_iou)