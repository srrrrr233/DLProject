import torch
import torchvision
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn
import numpy as np
import os
from phase4_data_aug import BasicFNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = "./experiment/data"
FINAL_RES_ROOT = "./experiment/phase4/result"
FINAL_MODEL_ROOT = "./experiment/phase4/model"
SEED = 42

torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
np.random.seed(SEED)

EPOCH_NUM = 35
learning_rate = 0.001
hidden_width = [256, 256, 128, 128]


aug_transform = torchvision.transforms.Compose([
    torchvision.transforms.RandomRotation(5),
    torchvision.transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    torchvision.transforms.ToTensor()
])

test_transform = torchvision.transforms.ToTensor()

train_dataset_final = torchvision.datasets.MNIST(
    root=DATA_ROOT, train=True, download=True, transform=aug_transform
)

test_dataset_final = torchvision.datasets.MNIST(
    root=DATA_ROOT, train=False, download=True, transform=test_transform
)

train_loader = DataLoader(train_dataset_final, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset_final, batch_size=1000, shuffle=False)


def run_final_training_and_testing():
    model = BasicFNN(hidden_width=hidden_width).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'train_acc': []}
    
    print(f"Starting Final Blind Training on {len(train_dataset_final)} samples for {EPOCH_NUM} epochs...")
    print("Test set is strictly isolated during this phase.")
    
    for epoch in range(EPOCH_NUM):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        scheduler.step()
        
        train_acc = 100 * correct / total
        epoch_loss = total_loss / len(train_loader)
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(train_acc)
        
        print(f"Epoch [{epoch+1:02d}/{EPOCH_NUM}] | Train Acc: {train_acc:.2f}% | Train Loss: {epoch_loss:.4f}")

    # training over, save the model
    print("\nTraining complete. Saving final models...")
    torch.save(model.state_dict(), os.path.join(FINAL_MODEL_ROOT, "mnist_final_weights.pth"))
    torch.save(model, os.path.join(FINAL_MODEL_ROOT, "mnist_final_full_model.pth"))

    # ==========================================
    # Final Evaluation
    # ==========================================
    print("\n" + "="*50)
    print("Initiating Final Evaluation on the 10,000 Unseen Test Set...")
    print("="*50)
    
    model.eval()
    t_correct, t_total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            t_total += labels.size(0)
            t_correct += (predicted == labels).sum().item()
            
    final_test_acc = 100 * t_correct / t_total
    print(f">>> FINAL TEST ACCURACY: {final_test_acc:.2f}% <<<")
    print("="*50)

    np.savez(os.path.join(FINAL_RES_ROOT, "final_eval_history.npz"), 
             train_loss=np.array(history['train_loss']), 
             train_acc=np.array(history['train_acc']),
             final_test_acc=np.array([final_test_acc]))

if __name__ == "__main__":
    os.makedirs(FINAL_RES_ROOT, exist_ok=True)
    os.makedirs(FINAL_MODEL_ROOT, exist_ok=True)
    run_final_training_and_testing()
