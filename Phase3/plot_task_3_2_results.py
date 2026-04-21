import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RES_ROOT = "./experiment/Phase3/result/model_capacity_without_bn_lr0.001_decay"
colors = ['#E63946','#2A9D8F', '#E9C46A', '#457B9D', '#7B2CBF']
configs = [
        "[32]",
        "[128, 64]",
        "[256, 128]",
        "[128, 128, 64, 64]",
        "[256, 256, 128, 128]"
    ]
labels = [
    "Small [32]",
    "Baseline [128, 64]", 
    "Wider [256, 128]",
    "Deeper [128, 128, 64, 64]",  
    "Massive [256, 256, 128, 128]"
]

def print_capacity_data():
    print("="*80)
    print("COMPREHENSIVE MODEL CAPACITY DATA")
    print("="*80)

    for i, config in enumerate(configs):
        file_path = os.path.join(RES_ROOT, f"model_capacity_{config}_results.npz")
        if not os.path.exists(file_path):
            print(f"File not exist: {file_path}")
            continue
        data = np.load(file_path)
        print(f"\n>>> Model: {labels[i]}")
        print(f"{'Epoch':<6} | {'Train Acc':<12} | {'Val Acc':<12} | {'Gap (Train-Val)':<15}")
        print("-" * 65)

        train_acc = data['train_acc']
        val_acc = data['val_acc']
        num_epochs = len(train_acc)

        for epoch in range(num_epochs):
            t_acc = train_acc[epoch]
            v_acc = val_acc[epoch]
            gap = t_acc - v_acc
            print(f"{epoch+1:<6} | {t_acc:>8.2f}%   | {v_acc:>8.2f}%   | {gap:>8.2f}%")

def plot_capacity_analysis():    
    data_dict = {}
    for config in configs:
        file_path = os.path.join(RES_ROOT, f"model_capacity_{config}_results.npz")
        if os.path.exists(file_path):
            data_dict[config] = np.load(file_path)
        else:
            print(f"Warning: Data for {config} not found.")
    if not data_dict:
        print("No data found! Exiting.")
        return

    # ==========================================
    # Fig1: Train acc
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.title("Task 3.2: Training Accuracy Comparison Across Capacities", fontsize=16)
    
    for i, config in enumerate(configs):
        if config in data_dict:
            train_acc = data_dict[config]['train_acc']
            epochs = range(1, len(train_acc) + 1)
            plt.plot(epochs, train_acc, 's-', label=labels[i], color=colors[i], linewidth=2, alpha=0.8)

    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Training Accuracy (%)", fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_2_1_train_acc_compare.png"), dpi=150)
    plt.close()

    # ==========================================
    # Fig 2：Val acc
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.title("Task 3.2: Validation Accuracy Comparison Across Capacities", fontsize=16)
    
    for i, config in enumerate(configs):
        if config in data_dict:
            val_acc = data_dict[config]['val_acc']
            epochs = range(1, len(val_acc) + 1)
            plt.plot(epochs, val_acc, 'o--', label=labels[i], color=colors[i], linewidth=2, alpha=0.8)
            plt.text(epochs[-1] + 0.2, val_acc[-1], f"{val_acc[-1]:.2f}%", color=colors[i], fontsize=11, va='center')
            

    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Validation Accuracy (%)", fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_2_2_val_acc_compare.png"), dpi=150)
    plt.close()

    # ==========================================
    # Fig 3 Gap of Train and Val acc
    # ==========================================
    selected_indices = [0, 1, 4]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    plt.suptitle("Task 3.2: Overfitting Gap Analysis by Model Capacity", fontsize=18, fontweight='bold')
    axes = axes.flatten()

    for idx, i in enumerate(selected_indices):
        config = configs[i]
        ax = axes[idx]
        if config in data_dict:
            train_acc = data_dict[config]['train_acc'][:25]
            val_acc = data_dict[config]['val_acc'][:25]
            epochs = range(1, len(train_acc) + 1)

            ax.plot(epochs, train_acc, 's-', label='Train Acc', color='royalblue', linewidth=2)
            ax.plot(epochs, val_acc, 'o--', label='Val Acc', color='darkorange', linewidth=2, alpha=0.8)
            
            ax.fill_between(epochs, train_acc, val_acc, where=(train_acc >= val_acc), 
                            color='gray', alpha=0.25, label='Overfitting Gap', interpolate=True)

            ax.set_title(f"{labels[i]}", fontsize=14)
            ax.set_xlabel("Epochs")
            if idx == 0:
                ax.set_ylabel("Accuracy (%)")
            ax.legend(loc='lower right')
            ax.grid(True, linestyle='--', alpha=0.6)
        else:
            ax.set_title(f"Data missing for {config}")
            ax.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_2_3_gap_subplots.png"), dpi=150)
    plt.close()


def plot_gap_difference():
    plt.figure(figsize=(12, 7))
    plt.title("Task 3.2: Overfitting Gap Comparison (Train Acc - Val Acc)", fontsize=16, fontweight='bold')
    
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Ideal State (No Gap)')

    for i, config in enumerate(configs):
        file_path = os.path.join(RES_ROOT, f"model_capacity_{config}_results.npz")
        if os.path.exists(file_path):
            data = np.load(file_path)
    
            train_acc = data['train_acc']
            val_acc = data['val_acc']
            gap = train_acc - val_acc
            
            epochs = range(1, len(gap) + 1)
            
            plt.plot(epochs, gap, 'o-', label=labels[i], color=colors[i], linewidth=2.5, alpha=0.85)
            
            plt.text(epochs[-1] + 0.2, gap[-1], f"{gap[-1]:.2f}%", color=colors[i], fontsize=11, va='center')
        else:
            print(f"Data for {config} not found.")

    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Gap (Train Acc - Val Acc) %", fontsize=14)
    plt.legend(loc='lower right', fontsize=12)

    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_ROOT, "plot_task3_2_4_pure_gap_comparison.png"), dpi=150)
    plt.close()

if __name__ == "__main__":
    print_capacity_data()
    print("Generating 3 separate capacity analysis plots...")
    plot_capacity_analysis()
    print("Generating gap difference plot...")
    plot_gap_difference()
    print("Done! Check your result folder.")
    