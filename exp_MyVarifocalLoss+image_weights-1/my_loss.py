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
def get_longtail_loss():
    """
    在这里配置你的长尾惩罚策略，不要去动 loss.py
    """
    print("🔥 [My Experiment] 正在初始化类别敏感权重...")

    # 1. 初始化 VOC 20类权重 (默认为1.0)
    voc_weights = [1.0] * 20

    # 2. 配置惩罚倍数 (根据你的 names 顺序)
    # 请再次确认你的 dataset.yaml 里的 names 顺序对应 Index
    # 假设: 4=Bottle, 9=Cow, 15=Pottedplant, 16=Sheep (注意这里我改回了标准的15/16)

    voc_weights[4] = 10.0  # Bottle
    voc_weights[9] = 20.0  # Cow
    voc_weights[15] = 10.0  # Pottedplant
    voc_weights[16] = 25.0  # Sheep

    print(f"   -> Cow (Index 9) Weight: {voc_weights[9]}")
    print(f"   -> Sheep (Index 16) Weight: {voc_weights[16]}")

    # 3. 实例化并返回
    return MyVarifocalLoss(
        alpha=0.75,
        gamma=2.0,
        class_weights=voc_weights
    )