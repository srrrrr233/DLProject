import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RES_ROOT = "./experiment/Phase3/result/regularization"

# Data file paths
FILE_WO_BN = os.path.join(RES_ROOT, "regularization_[256, 256, 128, 128]_1e-05_without_bn_results.npz")
FILE_W_BN = os.path.join(RES_ROOT, "regularization_[256, 256, 128, 128]_1e-05_with_bn_results.npz")

# Strategy mapping
STRATEGIES = [
    ('Baseline (No Reg)', 'no_reg'),
    ('Dropout (p=0.5)', 'dropout'),
    ('Weak L2 (1e-5)', 'l2')
]

# Color mapping for strategies
COLORS = {
    'Baseline (No Reg)': '#457B9D', # Blueish
    'Dropout (p=0.5)': '#E63946',   # Redish
    'Weak L2 (1e-5)': '#2A9D8F'     # Greenish
}

def load_data():
    if not (os.path.exists(FILE_WO_BN) and os.path.exists(FILE_W_BN)):
        print("Error: Data files not found. Please check paths.")
        return None, None
    return np.load(FILE_WO_BN), np.load(FILE_W_BN)

def print_bn_interaction_data(data_wo_bn, data_w_bn, max_epochs=25):
    print("="*90)
    print("COMPREHENSIVE BN vs REGULARIZATION INTERACTION DATA")
    print("="*90)
    
    for title, key_prefix in STRATEGIES:
        print(f"\n>>> Strategy: {title}")
        print(f"{'Epoch':<6} | {'Without BN (Val Acc | Gap)':<28} | {'With BN (Val Acc | Gap)':<28}")
        print("-" * 75)
        
        t_acc_wo = data_wo_bn[f'{key_prefix}_train_acc'][1:max_epochs]
        v_acc_wo = data_wo_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        t_acc_w = data_w_bn[f'{key_prefix}_train_acc'][1:max_epochs]
        v_acc_w = data_w_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        
        epochs_len = min(len(t_acc_wo), len(t_acc_w))
        for epoch in range(epochs_len):
            gap_wo = t_acc_wo[epoch] - v_acc_wo[epoch]
            gap_w = t_acc_w[epoch] - v_acc_w[epoch]
            
            s_wo = f"{v_acc_wo[epoch]:>6.2f}%  |  {gap_wo:>6.2f}%"
            s_w = f"{v_acc_w[epoch]:>6.2f}%  |  {gap_w:>6.2f}%"
            print(f"{epoch+1:<6} | {s_wo:<28} | {s_w:<28}")

def plot_bn_interaction_analysis(data_wo_bn, data_w_bn):
    max_epochs = 25
    
    # Overfitting Gap Diagnosis
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
    plt.suptitle("Task 3.3: BN vs Regularization - Overfitting Gap Diagnosis", fontsize=18, fontweight='bold')
    
    epochs = range(1, len(data_wo_bn['no_reg_train_acc'][1:max_epochs]) + 1)
    
    for col_idx, (title, key_prefix) in enumerate(STRATEGIES):
        # Top Row: Without BN
        ax_wo = axes[0, col_idx]
        t_wo = data_wo_bn[f'{key_prefix}_train_acc'][1:max_epochs]
        v_wo = data_wo_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        
        ax_wo.plot(epochs, t_wo, 's-', label='Train Acc', color='#457B9D', linewidth=2)
        ax_wo.plot(epochs, v_wo, 'o--', label='Val Acc', color='#E63946', linewidth=2)
        ax_wo.fill_between(epochs, t_wo, v_wo, where=(t_wo >= v_wo), color='gray', alpha=0.25)
        
        ax_wo.set_title(f"{title}\n(Without BN)", fontsize=14)
        ax_wo.grid(True, linestyle='--', alpha=0.6)
        if col_idx == 0: ax_wo.set_ylabel("Accuracy (%)", fontsize=12)
            
        # Bottom Row: With BN
        ax_w = axes[1, col_idx]
        t_w = data_w_bn[f'{key_prefix}_train_acc'][1:max_epochs]
        v_w = data_w_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        
        ax_w.plot(epochs, t_w, 's-', label='Train Acc', color='#457B9D', linewidth=2)
        ax_w.plot(epochs, v_w, 'o--', label='Val Acc', color='#E63946', linewidth=2)
        ax_w.fill_between(epochs, t_w, v_w, where=(t_w >= v_w), color='gray', alpha=0.25)
        
        ax_w.set_title(f"{title}\n(With BN)", fontsize=14)
        ax_w.set_xlabel("Epochs", fontsize=12)
        ax_w.grid(True, linestyle='--', alpha=0.6)
        if col_idx == 0: ax_w.set_ylabel("Accuracy (%)", fontsize=12)
        if col_idx == 2: ax_w.legend(loc='lower right')

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_3_BN_interaction_micro.png"), dpi=150)
    plt.close()

    # Validation Accuracy Race
    plt.figure(figsize=(12, 7))
    plt.title("Task 3.3: BN & Regularization Impact on Validation Accuracy", fontsize=16, fontweight='bold')
    
    for title, key_prefix in STRATEGIES:
        v_wo = data_wo_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        v_w = data_w_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        color = COLORS[title]
        
        plt.plot(epochs, v_wo, '--', color=color, alpha=0.6, linewidth=2, label=f"{title} (No BN)")
        plt.plot(epochs, v_w, 'o-', color=color, linewidth=2.5, label=f"{title} (With BN)")
        plt.text(epochs[-1] + 0.2, v_wo[-1], f"{v_wo[-1]:.2f}%", color=color, fontsize=11, va='center')
        plt.text(epochs[-1] + 0.2, v_w[-1], f"{v_w[-1]:.2f}%", color=color, fontsize=11, va='center')
        
    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Validation Accuracy (%)", fontsize=14)
    plt.legend(loc='lower right', fontsize=11, ncol=2)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_3_BN_interaction_val_acc.png"), dpi=150)
    plt.close()

    # Pure Gap Comparison
    plt.figure(figsize=(12, 7))
    plt.title("Task 3.3: Pure Overfitting Gap Comparison (With vs Without BN)", fontsize=16, fontweight='bold')
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Ideal State (No Gap)')
    
    for title, key_prefix in STRATEGIES:
        t_wo = data_wo_bn[f'{key_prefix}_train_acc'][1:max_epochs]
        v_wo = data_wo_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        gap_wo = t_wo - v_wo
        
        t_w = data_w_bn[f'{key_prefix}_train_acc'][1:max_epochs]
        v_w = data_w_bn[f'{key_prefix}_val_acc'][1:max_epochs]
        gap_w = t_w - v_w
        
        color = COLORS[title]
        
        plt.plot(epochs, gap_wo, '--', color=color, alpha=0.6, linewidth=2, label=f"{title} (No BN)")
        plt.plot(epochs, gap_w, 'o-', color=color, linewidth=2.5, label=f"{title} (With BN)")
        plt.text(epochs[-1] + 0.2, gap_wo[-1], f"{gap_wo[-1]:.2f}%", color=color, fontsize=11, va='center')
        plt.text(epochs[-1] + 0.2, gap_w[-1], f"{gap_w[-1]:.2f}%", color=color, fontsize=11, va='center')

    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Gap (Train Acc - Val Acc) %", fontsize=14)
    plt.legend(loc='lower right', fontsize=11, ncol=2)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_3_BN_interaction_pure_gap.png"), dpi=150)
    plt.close()

if __name__ == "__main__":
    d_wo_bn, d_w_bn = load_data()
    
    if d_wo_bn is not None and d_w_bn is not None:
        print("Loading successful. Printing data table...")
        print_bn_interaction_data(d_wo_bn, d_w_bn)
        print("\nGenerating BN Interaction plots...")
        plot_bn_interaction_analysis(d_wo_bn, d_w_bn)
        print("All plots finished! Check your result folder.")
        