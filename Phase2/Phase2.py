import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_root = r"C:\MNIST"
batch_size = 64  # 与Phase1一致
epochs = 20  # 与Phase1一致
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)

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
    generator=torch.Generator().manual_seed(seed)
)


train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True,
    num_workers=0, pin_memory=True  # num_workers=0适配Windows
)
val_loader = DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False,
    num_workers=0, pin_memory=True
)



class BasicFNN(nn.Module):
    def __init__(self, activation_fn=nn.ReLU()):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(28 * 28, 128)
        self.act1 = activation_fn
        self.linear2 = nn.Linear(128, 64)
        self.act2 = activation_fn
        self.linear3 = nn.Linear(64, 10)  # 输出logits，无softmax


        self.act1_out = None

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear1(x)
        self.act1_out = self.act1(x)
        x = self.act2(self.linear2(self.act1_out))
        logits = self.linear3(x)
        return logits



def init_zero(m):
    """零初始化：权重全0，偏置全0"""
    if isinstance(m, nn.Linear):
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)


def init_xavier(m):
    """Xavier/Glorot均匀初始化（Phase1原初始化），偏置全0"""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


def init_he(m):
    """He/Kaiming均匀初始化（针对ReLU），偏置全0"""
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
        nn.init.zeros_(m.bias)



init_functions = {
    "Zero_Init": init_zero,
    "Xavier_Init": init_xavier,
    "He_Init": init_he
}



def get_act1_1000(model, loader, device):
    model.eval()
    act1_vals = []
    count = 0
    with torch.no_grad():
        for images, _ in loader:
            if count >= 1000:
                break
            images = images.to(device, non_blocking=True)
            model(images)
            batch_act1 = model.act1_out.cpu().numpy()
            take = min(1000 - count, batch_act1.shape[0])
            act1_vals.append(batch_act1[:take])
            count += take

    act1_vals = np.concatenate(act1_vals, axis=0).flatten()
    model.train()
    return act1_vals



def calculate_act_stats(act_vals, bin_num=50):
    act_vals = act_vals.astype(np.float64)
    mean = round(np.mean(act_vals), 6)
    var = round(np.var(act_vals), 6)
    std = round(np.std(act_vals), 6)
    val_min = round(np.min(act_vals), 6)
    val_max = round(np.max(act_vals), 6)


    if np.all(act_vals == 0):
        return {
            "mean": mean, "var": var, "std": std, "range": (val_min, val_max),
            "zero_peak": len(act_vals), "non_zero_peak": 0, "peak_value": 0.0
        }


    hist_range = (0, val_max)
    counts, bins = np.histogram(act_vals, bins=bin_num, range=hist_range)
    bin_centers = (bins[:-1] + bins[1:]) / 2


    zero_peak = counts[0]
    non_zero_counts = counts[1:]
    non_zero_peak = non_zero_counts.max() if len(non_zero_counts) > 0 else 0


    peak_bin_idx = np.argmax(counts)
    peak_value = round(bin_centers[peak_bin_idx], 6)


    return {
        "mean": mean,
        "var": var,
        "std": std,
        "range": (val_min, val_max),
        "zero_peak": zero_peak,
        "non_zero_peak": non_zero_peak,
        "peak_value": peak_value
    }


def train_val_one_epoch(model, loader, criterion, optimizer, device, is_train=True):
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()


            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / total
    acc = 100 * correct / total
    return avg_loss, acc


def plot_curve(x, y1, y2, title, y1_label, y2_label, save_path=None):

    plt.figure(figsize=(10, 6))
    plt.plot(x, y1, label=y1_label, linewidth=2, marker='o', markersize=3)
    plt.plot(x, y2, label=y2_label, linewidth=2, marker='s', markersize=3)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('训练轮数（Epochs）', fontsize=12)
    plt.ylabel(y1_label, fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(range(1, epochs + 1, 2))
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()



print("=" * 80)
print("开始执行任务2.1：交叉熵损失替换与训练")
print("=" * 80)


model_21 = BasicFNN().to(device)
model_21.apply(init_xavier)
optimizer_21 = optim.SGD(model_21.parameters(), lr=0.01)
criterion_21 = nn.CrossEntropyLoss()


train_losses_21 = []
train_accs_21 = []

for epoch in tqdm(range(epochs), desc="任务2.1 训练中"):
    model_21.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model_21(images)
        loss = criterion_21(outputs, labels)

        optimizer_21.zero_grad()
        loss.backward()
        optimizer_21.step()


        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()


    epoch_train_loss = running_loss / len(train_dataset)
    epoch_train_acc = 100 * correct / total
    train_losses_21.append(epoch_train_loss)
    train_accs_21.append(epoch_train_acc)


    print(f"Epoch [{epoch + 1:2d}/{epochs}] | 训练损失: {epoch_train_loss:.4f} | 训练精度: {epoch_train_acc:.2f}%")


final_train_acc_21 = train_accs_21[-1]
final_train_loss_21 = train_losses_21[-1]
print("=" * 50)
print("任务2.1 最终结果（交叉熵损失）:")
print(f"最终训练精度: {final_train_acc_21:.2f}% | 最终训练损失: {final_train_loss_21:.4f}")
print("=" * 50)


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), train_losses_21, color='#e74c3c', linewidth=2, marker='o', markersize=3)
plt.xlabel('训练轮数（Epochs）', fontsize=12)
plt.ylabel('交叉熵损失', fontsize=12)
plt.title('Task2.1 训练损失曲线（SGD + 交叉熵）', fontsize=14, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(range(1, epochs + 1, 2))


plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), train_accs_21, color='#2ecc71', linewidth=2, marker='s', markersize=3)
plt.xlabel('训练轮数（Epochs）', fontsize=12)
plt.ylabel('训练精度（%）', fontsize=12)
plt.title('Task2.1 训练精度曲线（SGD + 交叉熵）', fontsize=14, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(range(1, epochs + 1, 2))
plt.ylim(0, 100)

plt.tight_layout()
save_path = r"E:\DL\plots\task21_train_curve.png"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()


print("=" * 80)
print("开始执行任务2.2：三种初始化方案对比与直方图绘制")
print("=" * 80)


lr = 0.01
criterion_mse = nn.MSELoss()
train_1000_loader = DataLoader(
    train_dataset, batch_size=64, shuffle=False,
    num_workers=0, pin_memory=True
)


for init_name, init_func in init_functions.items():
    print(f"\n正在处理：{init_name}")
    model_22 = BasicFNN().to(device)
    model_22.apply(init_func)
    optimizer_22 = optim.SGD(model_22.parameters(), lr=lr)
    model_22.train()

    act1_before = get_act1_1000(model_22, train_1000_loader, device)

    stats_before = calculate_act_stats(act1_before)
    print(f"第一次训练Step前 - 统计信息：")
    print(f"均值：{stats_before['mean']} | 方差：{stats_before['var']} | 标准差：{stats_before['std']} | 激活值范围：{stats_before['range']}")
    print(f"零值峰值频数：{stats_before['zero_peak']} | 非零值峰值频数：{stats_before['non_zero_peak']} | 整体峰值对应值：{stats_before['peak_value']}")


    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        labels_one_hot = torch.eye(10, device=device)[labels]
        outputs = model_22(images)
        loss = criterion_mse(outputs, labels_one_hot)
        optimizer_22.zero_grad()
        loss.backward()
        optimizer_22.step()
        break

    model_22.eval()


    act1_after = get_act1_1000(model_22, train_1000_loader, device)
    stats_after = calculate_act_stats(act1_after)
    print(f"第一次训练Step后 - 统计信息：")
    print(f"均值：{stats_after['mean']} | 方差：{stats_after['var']} | 标准差：{stats_after['std']} | 激活值范围：{stats_after['range']}")
    print(f"零值峰值频数：{stats_after['zero_peak']} | 非零值峰值频数：{stats_after['non_zero_peak']} | 整体峰值对应值：{stats_after['peak_value']}")


    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(act1_before, bins=50, color='#3498db', alpha=0.7, edgecolor='black')
    plt.title(f"{init_name} - 第一次训练Step前", fontsize=14, fontweight='bold')
    plt.xlabel("act1激活值", fontsize=12)
    plt.ylabel("频次", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.subplot(1, 2, 2)
    plt.hist(act1_after, bins=50, color='#e74c3c', alpha=0.7, edgecolor='black')
    plt.title(f"{init_name} - 第一次训练Step后", fontsize=14, fontweight='bold')
    plt.xlabel("act1激活值", fontsize=12)
    plt.ylabel("频次", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    save_path = fr"E:\DL\plots\task22_{init_name}_hist.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"{init_name} 直方图已保存至：{save_path}")

print("\n" + "=" * 50)
print("任务2.2 所有直方图绘制完成")
print("=" * 50)


print("=" * 80)
print("开始执行任务2.3：优化器对比与学习率搜索")
print("=" * 80)


lr_list = [1e-2, 1e-3, 1e-4]
optimizers_config = {
    "SGD_Momentum(0.9)": lambda model, lr: optim.SGD(model.parameters(), lr=lr, momentum=0.9),
    "Adam": lambda model, lr: optim.Adam(model.parameters(), lr=lr)
}
criterion = nn.CrossEntropyLoss()

all_results = {}


for optim_name, optim_func in optimizers_config.items():
    all_results[optim_name] = {}
    for lr in lr_list:
        print(f"\n正在训练：{optim_name} + LR={lr}")

        model_23 = BasicFNN().to(device)
        model_23.apply(init_xavier)
        optimizer = optim_func(model_23, lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)


        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        for epoch in tqdm(range(epochs), desc=f"LR={lr} 训练中"):
            train_loss, train_acc = train_val_one_epoch(model_23, train_loader, criterion, optimizer, device,
                                                        is_train=True)
            val_loss, val_acc = train_val_one_epoch(model_23, val_loader, criterion, optimizer, device, is_train=False)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)

            scheduler.step()

            print(f"{optim_name} | LR={lr} | Epoch [{epoch + 1:2d}/{epochs}] "
                  f"训练损失：{train_loss:.4f} | 训练精度：{train_acc:.2f}% "
                  f"验证损失：{val_loss:.4f} | 验证精度：{val_acc:.2f}%")


        all_results[optim_name][lr] = {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_accs": train_accs,
            "val_accs": val_accs,
            "final_val_loss": val_losses[-1],
            "final_val_acc": val_accs[-1]
        }

        # 4. 绘制当前组合的训练/验证曲线
        plot_curve(
            range(1, epochs + 1), train_losses, val_losses,
            f"Task2.3 {optim_name} LR={lr} 损失曲线",
            "训练损失", "验证损失",
            save_path=fr"E:\DL\plots\task23_{optim_name}_LR{lr}_loss.png"
        )
        plot_curve(
            range(1, epochs + 1), train_accs, val_accs,
            f"Task2.3 {optim_name} LR={lr} 精度曲线",
            "训练精度（%）", "验证精度（%）",
            save_path=fr"E:\DL\plots\task23_{optim_name}_LR{lr}_acc.png"
        )


print("\n" + "=" * 80)
print("任务2.3 所有优化器+学习率组合 最终验证集结果")
print("=" * 80)
for optim_name in optimizers_config:
    print(f"\n【{optim_name}】")
    for lr in lr_list:
        res = all_results[optim_name][lr]
        print(f"LR={lr} | 最终验证损失: {res['final_val_loss']:.4f} | 最终验证精度: {res['final_val_acc']:.2f}%")


print("\n" + "=" * 50)
print("绘制优化器最优LR收敛对比曲线")
print("=" * 50)
plt.figure(figsize=(10, 6))
for optim_name in optimizers_config:

    best_lr = min(lr_list, key=lambda x: all_results[optim_name][x]['final_val_loss'])
    val_losses = all_results[optim_name][best_lr]['val_losses']
    plt.plot(range(1, epochs + 1), val_losses, label=f"{optim_name} (LR={best_lr})", linewidth=2, marker='o',
             markersize=4)
plt.title("Task2.3 优化器最优LR 验证损失收敛对比", fontsize=14, fontweight='bold')
plt.xlabel('训练轮数（Epochs）', fontsize=12)
plt.ylabel('验证损失', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(range(1, epochs + 1, 2))
save_path = r"E:\DL\plots\task23_optimizers_convergence.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 80)
print("Phase2 所有任务（2.1/2.2/2.3）执行完成！")
print("所有图片已保存至：E:\DL\plots")
print("=" * 80)