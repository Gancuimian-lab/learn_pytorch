# 1. 导入库
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 2. 数据预处理
transform = transforms.Compose([transforms.ToTensor()]) # 把图片转成 PyTorch 能识别的张量格式
# 加载手写数字数据集
train_data = datasets.MNIST(root='dataset/MNIST', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)


# 3. 搭建极简神经网络
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.fc(x)


# 4. 初始化模型、损失函数、优化器
model = Net()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 5. 开始训练
print("开始训练...")
for epoch in range(2):  # 只跑2轮快速跑完
    total_loss = 0
    for img, label in train_loader:
        out = model(img)
        loss = loss_fn(out, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    print(f"第{epoch + 1}轮 loss: {total_loss / len(train_loader):.3f}")
print("训练完成！第一个神经网络跑通啦")