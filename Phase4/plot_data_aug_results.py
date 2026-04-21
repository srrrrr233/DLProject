import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RES_ROOT = "./experiment/Phase4/result"
DATA_FILE = os.path.join(RES_ROOT, "data_augmentation_results.npz")

def plot_augmentation_impact():
    if not os.path.exists(DATA_FILE):
        print(f"file not exist: {DATA_FILE}")
        return

    data = np.load(DATA_FILE)
    
    no_aug_loss = data['no_aug_loss']
    aug_loss = data['aug_loss']
    no_aug_val_acc = data['no_aug_val_acc']
    aug_val_acc = data['aug_val_acc']
    no_aug_train_acc = data['no_aug_train_acc']
    aug_train_acc = data['aug_train_acc']
    
    epochs = range(1, len(no_aug_loss) + 1)

    print("="*85)
    print(f"{'Epoch':<6} | {'Without Aug (Loss | Train | Val)':<35} | {'With Aug (Loss | Train | Val)':<35}")
    print("-" * 85)
    for i in range(len(epochs)):
        no_aug_str = f"{no_aug_loss[i]:.4f} | {no_aug_train_acc[i]:5.2f}% | {no_aug_val_acc[i]:5.2f}%"
        aug_str = f"{aug_loss[i]:.4f} | {aug_train_acc[i]:5.2f}% | {aug_val_acc[i]:5.2f}%"
        print(f"{i+1:<6} | {no_aug_str:<35} | {aug_str:<35}")
    print("="*85)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    plt.suptitle("Task 4.1: Impact of Data Augmentation on Model Training", fontsize=16, fontweight='bold', y=1.02)

    color_no_aug = '#457B9D'
    color_aug = '#E63946'

    # ==========================================
    # Training Loss 
    # ==========================================
    ax1.plot(epochs, no_aug_loss, '--', color=color_no_aug, linewidth=2.5, label='Without Augmentation', alpha=0.8)
    ax1.plot(epochs, aug_loss, 'o-', color=color_aug, linewidth=2, label='With Augmentation')
    
    ax1.set_title("Training Loss Convergence", fontsize=14)
    ax1.set_xlabel("Epochs", fontsize=12)
    ax1.set_ylabel("Cross Entropy Loss", fontsize=12)
    ax1.legend(loc='upper right', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # ==========================================
    # Validation Accuracy
    # ==========================================
    ax2.plot(epochs, no_aug_val_acc, '--', color=color_no_aug, linewidth=2.5, label='Without Augmentation', alpha=0.8)
    ax2.plot(epochs, aug_val_acc, 'o-', color=color_aug, linewidth=2, label='With Augmentation')
    plt.text(epochs[-1] + 0.2, no_aug_val_acc[-1], f"{no_aug_val_acc[-1]:.2f}%", color=color_no_aug, fontsize=11, va='center')
    plt.text(epochs[-1] + 0.2, aug_val_acc[-1], f"{aug_val_acc[-1]:.2f}%", color=color_aug, fontsize=11, va='center')
    
    ax2.set_title("Validation Accuracy (Generalization)", fontsize=14)
    ax2.set_xlabel("Epochs", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.legend(loc='lower right', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    save_path = os.path.join(RES_ROOT, "plot_task4_1_augmentation_impact.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Without Augmentation -> Val Acc: {no_aug_val_acc[-1]:.2f}%")
    print(f"With Augmentation    -> Val Acc: {aug_val_acc[-1]:.2f}%")

if __name__ == "__main__":
    plot_augmentation_impact()
    