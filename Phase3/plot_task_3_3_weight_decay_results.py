import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RES_ROOT = "./experiment/Phase3/result/regularization"

# Data file paths (based on the [256, 256, 128, 128] architecture)
FILE_1E5 = os.path.join(RES_ROOT, "regularization_[256, 256, 128, 128]_1e-05_with_bn_results.npz")
FILE_1E2 = os.path.join(RES_ROOT, "regularization_[256, 256, 128, 128]_0.01_without_bn_results.npz")
COLORS = ['#E63946', '#2A9D8F', '#E9C46A', '#457B9D', '#7B2CBF']

def load_data():
    """Load the npz files and return them. Return None if files are missing."""
    if not (os.path.exists(FILE_1E5) and os.path.exists(FILE_1E2)):
        print("Error: Data files not found. Please check the directory paths.")
        return None, None
    return np.load(FILE_1E5), np.load(FILE_1E2)

def print_weight_decay_data(configs):
    print("="*80)
    print("COMPREHENSIVE WEIGHT DECAY DATA")
    print("="*80)
    for name, train_acc, val_acc in configs:
        print(f"\n>>> Strategy: {name}")
        print(f"{'Epoch':<6} | {'Train Acc':<12} | {'Val Acc':<12} | {'Gap (Train-Val)':<15}")
        print("-" * 65)
        for epoch in range(len(train_acc)):
            t_acc = train_acc[epoch]
            v_acc = val_acc[epoch]
            gap = t_acc - v_acc
            print(f"{epoch+1:<6} | {t_acc:>8.2f}%   | {v_acc:>8.2f}%   | {gap:>8.2f}%")

def plot_weight_decay_analysis(data_1e5, data_1e2):
    max_epochs = 25
    
    # Extract the three configurations we care about
    configs = [
        ("Baseline (L2=0)", data_1e5['no_reg_train_acc'][:max_epochs], data_1e5['no_reg_val_acc'][:max_epochs]),
        ("Weak L2 (1e-5)", data_1e5['l2_train_acc'][:max_epochs], data_1e5['l2_val_acc'][:max_epochs]),
        ("Strong L2 (1e-2)", data_1e2['l2_train_acc'][:max_epochs], data_1e2['l2_val_acc'][:max_epochs])
    ]
    
    epochs = range(1, len(configs[0][1]) + 1)
    
    print_weight_decay_data(configs)

    # [Fig 1] Validation Accuracy Race
    plt.figure(figsize=(10, 6))
    plt.title("Task 3.3: Weight Decay Impact on Validation Accuracy", fontsize=16, fontweight='bold')
    
    for i, (name, _, val_acc) in enumerate(configs):
        plt.plot(epochs, val_acc, 'o-', label=name, color=COLORS[i], linewidth=2.5)
        plt.text(epochs[-1] + 0.2, val_acc[-1], f"{val_acc[-1]:.2f}%", color=COLORS[i], fontsize=11, va='center')
        
    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Validation Accuracy (%)", fontsize=14)
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_3_L2_val_acc.png"), dpi=150)
    plt.close()

    # [Fig 2] Train vs Val Gap Diagnosis (1x3 Subplots)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.suptitle("Task 3.3: Bias-Variance Diagnosis for Weight Decay", fontsize=18, fontweight='bold')
    
    for i, (name, train_acc, val_acc) in enumerate(configs):
        ax = axes[i]
        ax.plot(epochs, train_acc, 's-', label='Train Acc', color='#457B9D', linewidth=2)
        ax.plot(epochs, val_acc, 'o--', label='Val Acc', color='#E63946', linewidth=2)
        
        # Fill the gap where Train Acc > Val Acc
        ax.fill_between(epochs, train_acc, val_acc, where=(train_acc >= val_acc), 
                        color='gray', alpha=0.25, label='Overfitting Gap')
                        
        ax.set_title(name, fontsize=14)
        ax.set_xlabel("Epochs")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(85, 101) # Fix Y-axis to clearly show the drop in Strong L2
        ax.legend(loc='lower right')
        ax.grid(True, linestyle='--', alpha=0.6)
        
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_3_L2_micro_gap.png"), dpi=150)
    plt.close()
    
    # [Fig 3] Pure Gap Comparison
    plt.figure(figsize=(10, 6))
    plt.title("Task 3.3: Pure Overfitting Gap Comparison (Weight Decay)", fontsize=16, fontweight='bold')
    
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Ideal State (No Gap)')
    
    for i, (name, train_acc, val_acc) in enumerate(configs):
        gap = train_acc - val_acc
        plt.plot(epochs, gap, 'o-', label=name, color=COLORS[i], linewidth=2.5)
        plt.text(epochs[-1] + 0.2, gap[-1], f"{gap[-1]:.2f}%", color=COLORS[i], fontsize=11, va='center')
        
    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Gap (Train Acc - Val Acc) %", fontsize=14)
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_3_L2_pure_gap.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    d_1e5, d_1e2 = load_data()
    
    if d_1e5 is not None and d_1e2 is not None:
        print("Generating Weight Decay analysis plots (Macro + Micro + Pure Gap)...")
        plot_weight_decay_analysis(d_1e5, d_1e2)
        print("All plots finished! Check result folder.")
