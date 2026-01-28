import torch
import torch.nn as nn


class AlexNet_Demo(nn.Module):
    def __init__(self):
        super().__init__()
        # --- 第一部分：特征提取器 (补全了！) ---
        # 目标：把 [3, 224, 224] 变成 [256, 6, 6]
        self.features = nn.Sequential(
            # 1. 卷积层1
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # 2. 卷积层2
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # 3. 卷积层3
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # 4. 卷积层4
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # 5. 卷积层5
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # --- 第二部分：分类器 ---
        self.classifier = nn.Sequential(
            nn.Dropout(),
            # 这里的 9216 是怎么来的？ 256 * 6 * 6 = 9216
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, 10),  # 最终输出10个类
        )

    def forward(self, x):
        # 打印输入形状
        print(f"1. 原始输入形状: {x.shape}")

        # 经过特征提取
        x = self.features(x)
        print(f"2. 卷积后形状: {x.shape} (注意看这里变小了)")

        # 拍扁 (Flatten)
        # 自动计算 batch_size，剩下的拉直
        x = torch.flatten(x, 1)
        print(f"3. 拍扁后形状: {x.shape}")

        # 全连接分类
        x = self.classifier(x)
        print(f"4. 最终输出形状: {x.shape}")
        return x


# --- 运行测试 ---
model = AlexNet_Demo()

# 模拟输入 100 张 224x224 的彩色图片
input_imgs = torch.randn(100, 3, 224, 224)

# 运行模型
scores = model(input_imgs)
print("---------------------------------------------------------------")
print(scores)
print("---------------------------------------------------------------")
# 模拟分类决策
predicted_value, predicted_class_id = torch.max(scores, dim=1)
print("\n--- 结果示例 ---")
print(f"第4张图的预测类别ID: {predicted_class_id[4]}")