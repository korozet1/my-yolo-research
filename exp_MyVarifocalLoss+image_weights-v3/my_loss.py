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