import torch
import torchvision
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
import torch.nn as nn

import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = "./experiment/data"
RES_ROOT = "./experiment/Phase3/result"
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
np.random.seed(SEED)
EPOCH_NUM = 50
TASKS = ["bn_ablation", "model_capacity", "regularization"]
INIT_STRAREGIES = ["kaiming_he_init", "extreme_large_init", "extreme_small_init"]
LEARNING_RATES = [0.0001, 0.001, 0.01, 0.1, 1]
HIDDEN_WIDTHS = [[32], [128, 64], [256, 128], [128, 128, 64, 64], [256, 256, 128, 128]]
WEIGHT_DECAYS = [1e-5, 1e-2]
task = TASKS[1]
init_strategy = INIT_STRAREGIES[0] # hidden_width[0]:[128,64]
learning_rate = LEARNING_RATES[1]
hidden_width = HIDDEN_WIDTHS[1] # learning_rate[1]:0.001, init[0]:kaiming_he
weight_decay = WEIGHT_DECAYS[0] # learning_rate[1]:0.001, init[0]:kaiming_he, hidden_width[4]:[256, 256, 128, 128]
use_bn_for_reg = False

# Load Data
full_train_dataset = torchvision.datasets.MNIST(
    root=DATA_ROOT, train=True, download=True,
    transform=torchvision.transforms.ToTensor()
)
train_size = 1000
val_size = 59000
train_dataset, val_dataset = random_split(
    full_train_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)


class BasicFNN(nn.Module):
    def __init__(self, activation_fn=nn.ReLU(), init_strategy="kaiming_he_init", use_bn=False, hidden_width=[128, 64], use_dropout=False, dropout_p=0.5):
        super().__init__()
        self.use_bn = use_bn
        self.flatten = nn.Flatten()

        layers = []
        current_dim = 28*28
        for dim in hidden_width:
            layers.append(nn.Linear(current_dim, dim))
            layers.append(activation_fn)
            if use_bn:
                layers.append(nn.BatchNorm1d(dim))
            if use_dropout:
                layers.append(nn.Dropout(p=dropout_p))
            current_dim = dim
        self.hidden_layers_seq = nn.Sequential(*layers)
        self.output_layer = nn.Linear(current_dim, 10) # Output layer produces LOGITS

        self._init_weights(init_strategy)

    def _init_weights(self, strategy):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if strategy == "kaiming_he_init":
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                elif strategy == "extreme_large_init":
                    nn.init.constant_(m.weight, 100.0)
                elif strategy == "extreme_small_init":
                    nn.init.constant_(m.weight, 0.000001)
                else:
                    print("The init strategy is not defined. using default kaiming_he_init")
                    nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)
            
    def forward(self, x):
        x = self.flatten(x)
        x = self.hidden_layers_seq(x)
        logits = self.output_layer(x) # Output logits, not probabilities
        return logits


def train_and_evaluate(model, train_loader, val_loader, epochs=EPOCH_NUM, w_decay=0):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=w_decay)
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
            
        # evaluation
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
        print(f"Epoch [{epoch+1}/{epochs}] | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Loss: {history['train_loss'][-1]:.4f}")
    return history

def save_histories(hist_1, hist_2, hist_3, hist_4, filename):
    os.makedirs(RES_ROOT, exist_ok=True)
    full_path = os.path.join(RES_ROOT, filename)
    if task == "bn_ablation":
        np.savez(
            full_path,
            no_bn_loss=np.array(hist_1['train_loss']),
            no_bn_acc=np.array(hist_1['val_acc']),
            with_bn_loss=np.array(hist_2['train_loss']),
            with_bn_acc=np.array(hist_2['val_acc'])
        )
    elif task == "model_capacity":
        np.savez(
            full_path,
            train_loss=np.array(hist_1['train_loss']),
            train_acc=np.array(hist_1['train_acc']),
            val_acc=np.array(hist_1['val_acc'])
        )
    elif task == "regularization":
        np.savez(
            full_path,
            no_reg_loss=np.array(hist_1['train_loss']),
            no_reg_train_acc=np.array(hist_1['train_acc']),
            no_reg_val_acc=np.array(hist_1['val_acc']),
            l2_loss=np.array(hist_2['train_loss']),
            l2_train_acc=np.array(hist_2['train_acc']),
            l2_val_acc=np.array(hist_2['val_acc']),
            dropout_loss=np.array(hist_3['train_loss']),
            dropout_train_acc=np.array(hist_3['train_acc']),
            dropout_val_acc=np.array(hist_3['val_acc']),
            l2_dropout_loss=np.array(hist_4['train_loss']),
            l2_dropout_train_acc=np.array(hist_4['train_acc']),
            l2_dropout_val_acc=np.array(hist_4['val_acc'])
        )
    print(f"Saved to: {full_path}")


train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1000, shuffle=False)

if task == "bn_ablation":
    print("Training BasicFNN")
    model_no_bn = BasicFNN(init_strategy=init_strategy)
    history_no_bn = train_and_evaluate(model_no_bn, train_loader, val_loader)
    # print(history_no_bn)

    print("\nTraining FNN with BN")
    model_with_bn = BasicFNN(init_strategy=init_strategy, use_bn=True)
    history_with_bn = train_and_evaluate(model_with_bn, train_loader, val_loader)
    # print(history_with_bn)
    save_histories(history_no_bn, history_with_bn, None, None, f"{task}_{init_strategy}_{str(learning_rate)}_results.npz")
elif task == "model_capacity":
    print(f"Training BasicFNN with hidden width {hidden_width}")
    model = BasicFNN(hidden_width=hidden_width)
    history = train_and_evaluate(model, train_loader, val_loader)
    save_histories(history, None, None, None, f"{task}_{str(hidden_width)}_results.npz")
elif task == "regularization":
    print("Training without L2 or dropout")
    model_no_reg = BasicFNN(hidden_width=hidden_width, use_bn=use_bn_for_reg)
    history_no_reg = train_and_evaluate(model_no_reg, train_loader, val_loader)
    print("Training with L2 1e-5")
    model_l2 = BasicFNN(hidden_width=hidden_width, use_bn=use_bn_for_reg)
    history_l2 = train_and_evaluate(model_l2, train_loader, val_loader, w_decay=weight_decay)
    print("Training with dropout")
    model_dropout = BasicFNN(hidden_width=hidden_width, use_dropout=True, use_bn=use_bn_for_reg)
    history_dropout = train_and_evaluate(model_dropout, train_loader, val_loader)
    print("Training with L2 and dropout")
    model_l2_dropout = BasicFNN(hidden_width=hidden_width, use_dropout=True, use_bn=use_bn_for_reg)
    history_l2_dropout= train_and_evaluate(model_l2_dropout, train_loader, val_loader, w_decay=weight_decay)
    use_bn_config = "with_bn" if use_bn_for_reg else "without_bn"
    save_histories(history_no_reg, history_l2, history_dropout, history_l2_dropout, f"{task}_{str(hidden_width)}_{str(weight_decay)}_{use_bn_config}_results.npz")




