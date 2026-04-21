import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RES_ROOT = "./experiment/Phase3/result/regularization"
FILE_1E5_WO_BN = os.path.join(RES_ROOT, "regularization_[256, 256, 128, 128]_1e-05_without_bn_results.npz")
COLORS = ['#E63946', '#2A9D8F', '#E9C46A', '#457B9D']

def load_data():
    if not os.path.exists(FILE_1E5_WO_BN):
        print(f"Error: Could not find {FILE_1E5_WO_BN}")
        return None
    return np.load(FILE_1E5_WO_BN)

def print_regularization_data(strategies):
    print("="*80)
    print("COMPREHENSIVE REGULARIZATION DATA")
    print("="*80)
    for title, train_acc, val_acc in strategies:
        print(f"\n>>> Strategy: {title}")
        print(f"{'Epoch':<6} | {'Train Acc':<12} | {'Val Acc':<12} | {'Gap (Train-Val)':<15}")
        print("-" * 65)
        for epoch in range(len(train_acc)):
            t_acc = train_acc[epoch]
            v_acc = val_acc[epoch]
            gap = t_acc - v_acc
            print(f"{epoch+1:<6} | {t_acc:>8.2f}%   | {v_acc:>8.2f}%   | {gap:>8.2f}%")

def plot_regularization_analysis(data):
    max_epochs = 25
    
    # Structure the data for the 4 strategies and slice up to max_epochs
    strategies = [
        ("Baseline (No Regularization)", data['no_reg_train_acc'][1:max_epochs], data['no_reg_val_acc'][1:max_epochs]),
        ("Weak L2 Only (1e-5)", data['l2_train_acc'][1:max_epochs], data['l2_val_acc'][1:max_epochs]),
        ("Dropout Only (p=0.5)", data['dropout_train_acc'][1:max_epochs], data['dropout_val_acc'][1:max_epochs]),
        ("L2 (1e-5) + Dropout", data['l2_dropout_train_acc'][1:max_epochs], data['l2_dropout_val_acc'][1:max_epochs])
    ]

    epochs = range(1, len(strategies[0][1]) + 1)
    
    print_regularization_data(strategies)

    # =================================================================
    # Figure 1: Gap Diagnosis
    # =================================================================
    fig, axes = plt.subplots(1, 4, figsize=(32, 8))
    plt.suptitle("Task 3.3: Overfitting Gap Diagnosis across Regularization Strategies", fontsize=18, fontweight='bold')
    axes = axes.flatten()
    
    for i, (title, train_acc, val_acc) in enumerate(strategies):
        ax = axes[i]
        
        # Plot Train and Val Acc
        ax.plot(epochs, train_acc, 's-', label='Train Acc', color='#457B9D', linewidth=2)
        ax.plot(epochs, val_acc, 'o--', label='Val Acc', color='#E63946', linewidth=2)
        
        # Shade the Overfitting Gap (Variance)
        ax.fill_between(epochs, train_acc, val_acc, where=(train_acc >= val_acc), 
                        color='gray', alpha=0.25, label='Overfitting Gap')
        
        # Calculate and display the final gap value on the chart
        final_gap = train_acc[-1] - val_acc[-1]
        ax.text(epochs[-1] - 5, 88, f"Final Gap: {final_gap:.2f}%", 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'), fontsize=12)

        ax.set_title(title, fontsize=15)
        ax.set_xlabel("Epochs", fontsize=12)
        ax.set_ylabel("Accuracy (%)", fontsize=12)
        ax.set_ylim(85, 101)  # Fixed Y-axis to compare bias/variance visually across subplots
        ax.legend(loc='lower right')
        ax.grid(True, linestyle='--', alpha=0.6)
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plot1_path = os.path.join(RES_ROOT, "plot_task3_3_gap_diagnosis.png")
    plt.savefig(plot1_path, dpi=150)
    plt.close()
    print(f"Successfully generated Gap Diagnosis plot: {plot1_path}")

    # =================================================================
    # Figure 2: Validation Race
    # =================================================================
    plt.figure(figsize=(12, 7))
    plt.title("Task 3.3: Validation Accuracy Race (Final Performance)", fontsize=18, fontweight='bold')
    
    for i, (title, _, val_acc) in enumerate(strategies):
        plt.plot(epochs, val_acc, 'o-', label=title, color=COLORS[i], linewidth=2.5, alpha=0.9)
        plt.text(epochs[-1] + 0.2, val_acc[-1], f"{val_acc[-1]:.2f}%", color=COLORS[i], fontsize=11, va='center')
        
    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Validation Accuracy (%)", fontsize=14)
    plt.legend(loc='lower right', fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plot2_path = os.path.join(RES_ROOT, "plot_task3_3_val_acc_race.png")
    plt.tight_layout()
    plt.savefig(plot2_path, dpi=150)
    plt.close()
    print(f"Successfully generated Validation Race plot: {plot2_path}")

    # =================================================================
    # Figure 3: Pure Gap Comparison
    # =================================================================
    plt.figure(figsize=(12, 7))
    plt.title("Task 3.3: Pure Overfitting Gap Comparison (Train Acc - Val Acc)", fontsize=18, fontweight='bold')
    
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Ideal State (No Gap)')
    
    for i, (title, train_acc, val_acc) in enumerate(strategies):
        gap = train_acc - val_acc
        plt.plot(epochs, gap, 'o-', label=title, color=COLORS[i], linewidth=2.5, alpha=0.9)
        plt.text(epochs[-1] + 0.2, gap[-1], f"{gap[-1]:.2f}%", color=COLORS[i], fontsize=11, va='center')
        
    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Gap (Train Acc - Val Acc) %", fontsize=14)
    plt.legend(loc='lower right', fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plot3_path = os.path.join(RES_ROOT, "plot_task3_3_pure_gap_race.png")
    plt.tight_layout()
    plt.savefig(plot3_path, dpi=150)
    plt.close()
    print(f"Successfully generated Pure Gap Comparison plot: {plot3_path}")


if __name__ == "__main__":
    print("Loading data for analysis...")
    data = load_data()
    
    if data is not None:
        print("Data loaded successfully. Generating plots...")
        plot_regularization_analysis(data)
        print("All plots finished! Check result folder.")
