import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import matplotlib.pyplot as plt
import numpy as np
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_root = r"C:\MNIST"
full_train_dataset = torchvision.datasets.MNIST(
    root=data_root, train=True, download=True,
    transform=torchvision.transforms.ToTensor()
)
test_dataset = torchvision.datasets.MNIST(
    root=data_root, train=False, download=True,
    transform=torchvision.transforms.ToTensor()
)
train_size = 54000
val_size = 6000
train_dataset, val_dataset = random_split(
    full_train_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
train_loader = DataLoader(
    train_dataset, batch_size=64, shuffle=True,
    num_workers=0, pin_memory=True
)

class BasicFNN(nn.Module):
    def __init__(self, activation_fn=nn.ReLU()):
        super().__init__()
        self.flatten = nn.Flatten()  # 展平28*28→784
        self.linear1 = nn.Linear(28*28, 128)
        self.act1 = activation_fn
        self.linear2 = nn.Linear(128, 64)
        self.act2 = activation_fn
        self.linear3 = nn.Linear(64, 10)  # 输出logits，无softmax

        # 按模板初始化：Xavier均匀初始化权重，偏置置0
        self._init_weights()

    def _init_weights(self):
        for layer in [self.linear1, self.linear2, self.linear3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):

        x = self.flatten(x)
        x = self.act1(self.linear1(x))
        x = self.act2(self.linear2(x))
        logits = self.linear3(x)
        return logits
model = BasicFNN().to(device)
lr = 0.01
optimizer = optim.SGD(model.parameters(), lr=lr)  # 无动量、无权重衰减
criterion = nn.MSELoss()


def one_hot_encode(labels, num_classes=10):
    return torch.eye(num_classes, device=labels.device)[labels]


epochs = 20
train_losses = []
train_accuracies = []


model.train()
for epoch in range(epochs):
    running_loss = 0.0
    correct = 0
    total = 0


    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        labels_one_hot = one_hot_encode(labels)
        outputs = model(images)
        loss = criterion(outputs, labels_one_hot)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()


    epoch_avg_loss = running_loss / len(train_dataset)
    epoch_acc = 100 * correct / total
    train_losses.append(epoch_avg_loss)
    train_accuracies.append(epoch_acc)


    print(f"Epoch [{epoch+1:2d}/{epochs}] | 训练损失: {epoch_avg_loss:.4f} | 训练精度: {epoch_acc:.2f}%")


final_acc = train_accuracies[-1]
final_loss = train_losses[-1]
print("="*50)
print(f"Phase1 最终训练结果（{epochs}轮）:")
print(f"最终训练精度: {final_acc:.2f}% | 最终训练损失: {final_loss:.4f}")
print("="*50)


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs+1), train_losses, color='#e74c3c', linewidth=2, marker='o', markersize=3)
plt.xlabel('训练轮数（Epochs）', fontsize=12)
plt.ylabel('MSE损失', fontsize=12)
plt.title('Phase1 训练损失曲线（SGD + MSE）', fontsize=14, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(range(1, epochs+1, 2))


plt.subplot(1, 2, 2)
plt.plot(range(1, epochs+1), train_accuracies, color='#2ecc71', linewidth=2, marker='s', markersize=3)
plt.xlabel('训练轮数（Epochs）', fontsize=12)
plt.ylabel('训练精度（%）', fontsize=12)
plt.title('Phase1 训练精度曲线（SGD + MSE）', fontsize=14, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(range(1, epochs+1, 2))
plt.ylim(0, 100)

plt.tight_layout()  
plt.show()
