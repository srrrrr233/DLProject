import torch
import torchvision
from torch.utils.data import DataLoader, random_split, Subset
import torch.optim as optim
import torch.nn as nn
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = "./experiment/data"
RES_ROOT = "./experiment/Phase4/result" 
MODEL_ROOT = "./experiment/Phase4/model"
SEED = 42

torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
np.random.seed(SEED)

EPOCH_NUM = 40
learning_rate = 0.001
hidden_width = [256, 256, 128, 128]


base_transform = torchvision.transforms.ToTensor()

aug_transform = torchvision.transforms.Compose([
    torchvision.transforms.RandomRotation(5),
    torchvision.transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    torchvision.transforms.ToTensor()
])


full_train_dataset_base = torchvision.datasets.MNIST(
    root=DATA_ROOT, train=True, download=True, transform=base_transform
)
train_size = 54000
val_size = 6000
train_dataset_no_aug, val_dataset = random_split(
    full_train_dataset_base, [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_indices = train_dataset_no_aug.indices
full_train_dataset_aug = torchvision.datasets.MNIST(
    root=DATA_ROOT, train=True, download=True, transform=aug_transform
)
train_dataset_aug = Subset(full_train_dataset_aug, train_indices)



class BasicFNN(nn.Module):
    def __init__(self, activation_fn=nn.ReLU(), use_bn=True, hidden_width=[256, 256, 128, 128]):
        super().__init__()
        self.flatten = nn.Flatten()
        
        layers = []
        current_dim = 28 * 28
        for dim in hidden_width:
            layers.append(nn.Linear(current_dim, dim))
            layers.append(activation_fn)
            if use_bn:
                layers.append(nn.BatchNorm1d(dim))
            current_dim = dim
            
        self.hidden_layers_seq = nn.Sequential(*layers)
        self.output_layer = nn.Linear(current_dim, 10)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.flatten(x)
        x = self.hidden_layers_seq(x)
        logits = self.output_layer(x)
        return logits


def train_and_evaluate(model, train_loader, val_loader, epochs=EPOCH_NUM):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
        scheduler.step()
            
        # Evaluation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        history['train_loss'].append(total_loss / len(train_loader))
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch [{epoch+1:02d}/{epochs}] | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Loss: {history['train_loss'][-1]:.4f}")
        
    return history

def save_histories(hist_no_aug, hist_aug, filename):
    os.makedirs(RES_ROOT, exist_ok=True)
    full_path = os.path.join(RES_ROOT, filename)
    
    np.savez(
        full_path,
        no_aug_loss=np.array(hist_no_aug['train_loss']),
        no_aug_train_acc=np.array(hist_no_aug['train_acc']),
        no_aug_val_acc=np.array(hist_no_aug['val_acc']),
        aug_loss=np.array(hist_aug['train_loss']),
        aug_train_acc=np.array(hist_aug['train_acc']),
        aug_val_acc=np.array(hist_aug['val_acc'])
    )
    print(f"\nResults successfully saved to: {full_path}")


if __name__ == "__main__":
    train_loader_no_aug = DataLoader(train_dataset_no_aug, batch_size=64, shuffle=True)
    train_loader_aug = DataLoader(train_dataset_aug, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1000, shuffle=False)

    print(f"--- Task 4.1: Training Massive Model [256, 256, 128, 128] WITHOUT Data Augmentation ---")
    model_no_aug = BasicFNN(hidden_width=hidden_width, use_bn=True)
    history_no_aug = train_and_evaluate(model_no_aug, train_loader_no_aug, val_loader)

    print(f"\n--- Task 4.1: Training Massive Model [256, 256, 128, 128] WITH Data Augmentation ---")
    model_aug = BasicFNN(hidden_width=hidden_width, use_bn=True)
    history_aug = train_and_evaluate(model_aug, train_loader_aug, val_loader)
    torch.save(model_aug, os.path.join(MODEL_ROOT, "massive_aug_best.pth"))

    save_histories(history_no_aug, history_aug, "data_augmentation_results.npz")
