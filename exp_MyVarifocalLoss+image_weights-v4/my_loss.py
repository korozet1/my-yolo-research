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


# ================= 2. 配置函数 =================
# ================= 2. 配置函数 (V4: 极限施压版) =================
def get_longtail_loss():
    """
    调整策略 V4 (极限施压):
    在 V3 成功的基础上，针对还未突破 20% Recall 的"钉子户"进行定点爆破。
    1. Bottle: 20 -> 30 (最高优先级，强行提分)
    2. Pottedplant: 15 -> 20 (加大力度)
    3. Bird: 5 -> 10 (希望能追上 Boat 的表现)
    4. 其他保持不变，稳住 mAP 基本盘。
    """
    print("🔥 [My Experiment V4] 加载极限施压权重...")

    # 1. 初始化
    voc_weights = [1.0] * 20

    # 2. 权重配置

    # --- 特级重症监护 (死磕到底) ---
    voc_weights[4] = 30.0  # Bottle (↑ 激进提升，挑战极限)
    voc_weights[16] = 25.0  # Sheep  (-> 保持，防止过拟合)

    # --- 重症监护 ---
    voc_weights[9] = 15.0  # Cow    (-> 保持，目前平衡得很好)
    voc_weights[15] = 20.0  # Pottedplant (↑ 提升至与 Cow 同级)

    # --- 普通长尾 ---
    voc_weights[3] = 8.0  # Boat (-> 保持，0.52 已经很高了)
    voc_weights[2] = 10.0  # Bird (↑ 提升一倍，争取突破 0.5)

    print(f"   -> Max Weight: Bottle({voc_weights[4]}), Sheep({voc_weights[16]})")
    print(f"   -> Upgraded: Pottedplant({voc_weights[15]}), Bird({voc_weights[2]})")

    # 3. 实例化
    return MyVarifocalLoss(
        alpha=0.75,
        gamma=2.0,
        class_weights=voc_weights
    )