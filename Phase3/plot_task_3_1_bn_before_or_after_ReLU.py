import numpy as np
import matplotlib.pyplot as plt
import os

RES_ROOT_AFTER = "./experiment/Phase3/result/bn_ablation_after_ReLu"
RES_ROOT_BEFORE = "./experiment/Phase3/result/bn_ablation_before_ReLu"

def plot_bn_position_comparison(init_strategy="kaiming_he_init", lr="0.01"):
    file_after = os.path.join(RES_ROOT_AFTER, f"bn_ablation_{init_strategy}_{lr}_results.npz")
    file_before = os.path.join(RES_ROOT_BEFORE, f"bn_ablation_{init_strategy}_{lr}_results.npz")
    if not os.path.exists(file_after) or not os.path.exists(file_before):
        print(f"file not exist: Init={init_strategy}, LR={lr}")
        return
    print("======reading data======")
    data_after = np.load(file_after)
    data_before = np.load(file_before)

    epochs = range(1, len(data_after['with_bn_acc']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # ------------------ Loss Plot ------------------
    ax1.plot(epochs, data_after['no_bn_loss'], 'k--', label='Baseline (WO BN)', alpha=0.5)
    ax1.plot(epochs, data_after['with_bn_loss'], 's-', color='firebrick', linewidth=2, label='BN After ReLU')
    ax1.plot(epochs, data_before['with_bn_loss'], 'o-', color='teal', linewidth=2, label='BN Before ReLU')
    
    ax1.set_title(f"Training Loss (Init: {init_strategy}, LR: {lr})", fontsize=14)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    # ------------------ Accuracy Plot ------------------
    ax2.plot(epochs, data_after['no_bn_acc'], 'k--', label='Baseline (No BN)', alpha=0.5)
    ax2.plot(epochs, data_after['with_bn_acc'], 's-', color='firebrick', linewidth=2, label='BN After ReLU')
    ax2.plot(epochs, data_before['with_bn_acc'], 'o-', color='teal', linewidth=2, label='BN Before ReLU')
    
    ax2.set_title(f"Validation Accuracy (Init: {init_strategy}, LR: {lr})", fontsize=14)
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.suptitle('Batch Normalization Position: Before vs. After Activation', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_filename = f"plot_bn_position_{init_strategy}_{lr}.png"
    plt.savefig(os.path.join(RES_ROOT_AFTER, save_filename), dpi=150)
    print(f"saved to: {os.path.join(RES_ROOT_AFTER, save_filename)}")


if __name__ == "__main__":
    plot_bn_position_comparison(init_strategy="kaiming_he_init", lr="0.001")
    plot_bn_position_comparison(init_strategy="kaiming_he_init", lr="1")
    