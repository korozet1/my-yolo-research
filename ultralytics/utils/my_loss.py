import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ================= 0. 论文核心: 自适应温度管理器 =================
class AdaptiveTemperatureManager:
    def __init__(self, class_counts, tau_min=0.07, tau_max=1.0):
        """
        实现 FeatRecon 论文中的动态温度调整公式。
        公式: tau_k = (1 - 0.5 * (1 + cos(pi * (Nk - Nmin)/(Nmax - Nmin)))) * (tau_max - tau_min) + tau_min

        Args:
            class_counts (list/array): 每一类的样本数量 [N1, N2, ..., N20]
            tau_min (float): 头部类的温度 (对应样本多，边界严，建议 0.07)
            tau_max (float): 尾部类的温度 (对应样本少，容错高，建议 1.0)
        """
        self.class_counts = np.array(class_counts)
        self.tau_min = tau_min
        self.tau_max = tau_max

        # 预计算每一类的 tau 值
        self.taus = self._compute_taus()
        print("\n🔥 [FeatRecon] 动态温度系数已生成:")
        print(f"   -> Min Temp (Head): {self.taus.min():.4f} | Max Temp (Tail): {self.taus.max():.4f}")
        # 打印几个关键类别的温度供检查 (Sheep, Person)
        if len(self.taus) > 16:
            print(f"   -> Example: Person(Head)={self.taus[14]:.4f}, Sheep(Tail)={self.taus[16]:.4f}")

    def _compute_taus(self):
        N = self.class_counts
        N_min = N.min()
        N_max = N.max()

        # 避免除零错误
        if N_max == N_min:
            return torch.ones(len(N)) * self.tau_min

        # 计算余弦项: cos(pi * (Nk - Nmin)/(Nmax - Nmin))
        # 样本越多 -> 值越接近 cos(pi)=-1 -> (1+cos)接近0 -> tau 接近 tau_min
        # 样本越少 -> 值越接近 cos(0)=1   -> (1+cos)接近2 -> tau 接近 tau_max
        cos_term = np.cos(np.pi * (N - N_min) / (N_max - N_min))

        # 论文公式 (11)
        tau_k = (1 - 0.5 * (1 + cos_term)) * (self.tau_max - self.tau_min) + self.tau_min

        return torch.tensor(tau_k, dtype=torch.float32)

    def get_scaled_logits(self, logits, device):
        """
        对 logits 进行缩放: logits_new = logits / tau
        """
        if self.taus.device != device:
            self.taus = self.taus.to(device)

        # 假设 logits 维度是 [Batch, Anchors, Classes] 或 [Batch, Classes, ...]
        # 我们需要确保 taus 的维度能广播到 logits
        # 针对 YOLO 输出通常是 [B, A, C] 或 [B, C, A]，这里做简单处理
        # 无论 logits 是什么形状，只要最后一维是类别数 C 即可
        return logits / self.taus


# ================= 1. Loss 类定义 =================
class MyVarifocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='none', class_weights=None, temp_manager=None):
        """
        支持类别敏感学习 (CSL) + 动态温度调整 (FeatRecon) 的 Varifocal Loss
        """
        super(MyVarifocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.temp_manager = temp_manager  # 新增温度管理器

        # 将权重保存下来
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights).float()
        else:
            self.class_weights = None

    def forward(self, pred, target):
        # ---------------------------------------------------
        # [新增] 动态温度调整 (FeatRecon)
        # ---------------------------------------------------
        if self.temp_manager is not None:
            # 在 sigmoid 之前，先除以温度系数
            # 这会改变梯度的陡峭程度：尾部类温度高 -> 梯度平缓；头部类温度低 -> 梯度尖锐
            pred = self.temp_manager.get_scaled_logits(pred, pred.device)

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


# ================= 2. 配置函数 (V4: FeatRecon 增强版) =================
def get_longtail_loss():
    """
    调整策略 V4 (FeatRecon 版):
    1. 保留原本的手动加权策略 (Inverse Frequency)。
    2. 新增动态温度调整，基于 VOC 真实样本分布。
    """
    print("🔥 [My Experiment V4] 启用 FeatRecon 动态温度 + 长尾加权...")

    # 1. 原始权重配置 (你的策略)
    voc_weights = [1.0] * 20
    # First Tier
    voc_weights[16] = 25.0  # Sheep
    voc_weights[9] = 20.0  # Cow
    voc_weights[4] = 20.0  # Bottle
    # Second Tier
    voc_weights[15] = 15.0  # Pottedplant
    # Third Tier
    voc_weights[3] = 8.0  # Boat
    voc_weights[2] = 5.0  # Bird

    # 2. [关键] 配置 VOC 样本统计以计算温度
    # 这里的数字是 VOC Trainval 的近似统计值 (Person最多, Sheep/Cow最少)
    # 顺序对应 VOC 的字母序:
    # [Aeroplane, Bicycle, Bird, Boat, Bottle, Bus, Car, Cat, Chair, Cow,
    #  Diningtable, Dog, Horse, Motorbike, Person, Pottedplant, Sheep, Sofa, Train, Tvmonitor]
    voc_instance_counts = [
        1171,  # 0: Aeroplane
        1064,  # 1: Bicycle
        308,  # 2: Bird (Red)
        227,  # 3: Boat (Red)
        95,  # 4: Bottle (Red - Top 3 scarce)
        822,  # 5: Bus
        3267,  # 6: Car
        1593,  # 7: Cat
        3152,  # 8: Chair
        84,  # 9: Cow (Red - Top 2 scarce)
        824,  # 10: Diningtable
        2025,  # 11: Dog
        1072,  # 12: Horse
        1052,  # 13: Motorbike
        13256,  # 14: Person (Head Class!)
        158,  # 15: Pottedplant (Red)
        49,  # 16: Sheep (Red - Most scarce!)
        814,  # 17: Sofa
        925,  # 18: Train
        1108  # 19: Tvmonitor
    ]

    # 3. 初始化温度管理器
    temp_manager = AdaptiveTemperatureManager(
        class_counts=voc_instance_counts,
        tau_min=0.07,  # 头部类 (Person) 温度 -> 0.07 (梯度尖锐，学得细)
        tau_max=1.0  # 尾部类 (Sheep) 温度 -> 1.0 (梯度平缓，防过拟合)
    )

    # 4. 实例化 Loss
    return MyVarifocalLoss(
        alpha=0.75,
        gamma=2.0,
        class_weights=voc_weights,
        temp_manager=temp_manager  # 传入管理器
    )


def bbox_wiou(box1, box2, xywh=True):
    # ... (WIoU 代码保持不变) ...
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
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
    c2 = cw ** 2 + ch ** 2 + 1e-16

    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
            (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4

    dist = torch.exp(rho2 / c2)

    # 4. WIoU v3
    loss_iou = 1 - iou
    loss_wiou_v1 = dist * loss_iou

    beta = loss_iou.detach() / loss_wiou_v1.detach()
    alpha, delta = 1.9, 3.0
    r = beta / (delta * torch.pow(alpha, beta - delta))

    return 1 - (r * dist * loss_iou)