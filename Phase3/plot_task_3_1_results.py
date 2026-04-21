import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

RES_ROOT = "./experiment/Phase3/result/bn_ablation_after_ReLu"

def print_ablation_data():
    lrs = ["0.0001", "0.001", "0.01", "0.1", "1"]
    inits = ["extreme_small_init", "extreme_large_init", "kaiming_he_init"]

    print("="*90)
    print("COMPREHENSIVE BATCH NORMALIZATION ABLATION DATA")
    print("="*90)

    for init in inits:
        for lr in lrs:
            file_path = os.path.join(RES_ROOT, f"bn_ablation_{init}_{lr}_results.npz")
            if not os.path.exists(file_path):
                print(f"file not exist: {file_path}")
                continue
            data = np.load(file_path)
            print(f"\n>>> Init: {init.upper()} | Learning Rate: {lr}")
            print(f"{'Epoch':<6} | {'WO BN Loss':<12} | {'With BN Loss':<12} | {'WO BN Val Acc':<15} | {'With BN Val Acc':<15}")
            print("-" * 85)

            num_epochs = len(data['no_bn_acc'])
            # epochs_to_print = list(range(3)) + list(range(num_epochs-3, num_epochs))
            epochs_to_print = list(range(num_epochs))
            # epochs_to_print = list(range(num_epochs-1, num_epochs))
            for epoch in epochs_to_print:
                # print(f"{'...':<6} | {'...':<12} | {'...':<12} | {'...':<15} | {'...':<15}")
                no_loss = data['no_bn_loss'][epoch]
                with_loss = data['with_bn_loss'][epoch]
                no_acc = data['no_bn_acc'][epoch]
                with_acc = data['with_bn_acc'][epoch]
                print(f"{epoch+1:<6} | {no_loss:<12.4f} | {with_loss:<12.4f} | {no_acc:>6.2f}% {' ':<7} | {with_acc:>6.2f}%")


def plot_ablation_grid(iterator_list, iter_type, save_filename, title):
    num_rows = len(iterator_list)
    fig, axes = plt.subplots(nrows=num_rows, ncols=2, figsize=(16, 4 * num_rows))
    plt.suptitle(title, fontsize=18, fontweight='bold')
    if num_rows == 1:
        axes = np.array([axes])
    for i, item in enumerate(iterator_list):
        ax_acc = axes[i, 0]
        ax_loss = axes[i, 1]

        if iter_type == 'lr':
            file_path = os.path.join(RES_ROOT, f"bn_ablation_kaiming_he_init_{item}_results.npz")
            row_label = f"Learning Rate = {item}"
        else:
            file_path = os.path.join(RES_ROOT, f"bn_ablation_{item}_0.001_results.npz")
            row_label = f"Init = {item}"
        if not os.path.exists(file_path):
            print(f"File not exist: {file_path}")
            continue

        data = np.load(file_path)
        # start_idx = 1 if (iter_type == 'lr' and item == "1") else 0
        start_idx = 0
        epochs = range(start_idx + 1, len(data['no_bn_acc']) + 1)
        loss_no = data['no_bn_loss'][start_idx:]
        loss_with = data['with_bn_loss'][start_idx:]
        acc_no = data['no_bn_acc'][start_idx:]
        acc_with = data['with_bn_acc'][start_idx:]
        title_suffix = " (Epoch 1 Omitted)" if start_idx == 1 else ""

        ax_acc.plot(epochs, acc_no, 'o--', label='WO BN (Val Acc)', alpha=0.7, color='lightcoral')
        ax_acc.plot(epochs, acc_with, 's-', label='With BN (Val Acc)', linewidth=2, color='firebrick')
        ax_acc.set_title(f"{row_label} - Accuracy{title_suffix}", fontsize=14)
        ax_acc.set_xlabel("Epochs")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.legend()
        ax_acc.grid(True, linestyle='--', alpha=0.6)

        ax_loss.plot(epochs, loss_no, 'o--', label='WO BN (Loss)', alpha=0.7, color='cornflowerblue')
        ax_loss.plot(epochs, loss_with, 's-', label='With BN (Loss)', linewidth=2, color='darkblue')
        ax_loss.set_title(f"{row_label} - Loss{title_suffix}", fontsize=14)
        ax_loss.set_xlabel("Epochs")
        ax_loss.set_ylabel("Training Loss")
        ax_loss.legend()
        ax_loss.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0.02, 1, 0.97]) 
    plt.savefig(os.path.join(RES_ROOT, save_filename), dpi=150)
    plt.close()

def plot_bn_ablation():
    # lrs = ["0.0001", "0.001", "0.01", "0.1", "1"]
    lrs = ["0.001", "0.01", "0.1"]
    inits = ["extreme_small_init", "extreme_large_init", "kaiming_he_init"]

    print("Generating Learning Rate Grid...")
    plot_ablation_grid(
        iterator_list=lrs, 
        iter_type='lr', 
        save_filename="plot_task3_1_lr.png", 
        title="Task 3.1: BN Effect Across LRs (Acc vs Loss)"
    )

def plot_hyperparameter_robustness():
    lrs = [0.0001, 0.001, 0.01, 0.1, 1]
    init_strategy = "kaiming_he_init"
    
    no_bn_peak_accs = []
    with_bn_peak_accs = []
    valid_lrs = []
    
    print("Generating Hyperparameter Robustness Landscape...")
    
    for lr in lrs:
        file_path = os.path.join(RES_ROOT, f"bn_ablation_{init_strategy}_{str(lr)}_results.npz")
        if not os.path.exists(file_path):
            print(f"  [Warning] File not found for LR={str(lr)}: {file_path}")
            continue
            
        data = np.load(file_path)
        peak_no_bn = np.max(data['no_bn_acc'][5:20])
        peak_with_bn = np.max(data['with_bn_acc'][5:20])
        no_bn_peak_accs.append(peak_no_bn)
        with_bn_peak_accs.append(peak_with_bn)
        valid_lrs.append(lr)
        
    if not valid_lrs:
        print("  [Error] No valid data found for robustness plot.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(valid_lrs, no_bn_peak_accs, 'o--', color='lightcoral', 
             markersize=9, linewidth=2, label='WO BN (Peak Val Acc)', alpha=0.8)
    plt.plot(valid_lrs, with_bn_peak_accs, 's-', color='firebrick', 
             markersize=9, linewidth=3, label='With BN (Peak Val Acc)')
    plt.xscale('log')
    plt.title("Hyperparameter Robustness: Learning Rate Sensitivity\n(Kaiming He Initialization)", 
              fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Learning Rate (Log Scale)", fontsize=14)
    plt.ylabel("Peak Validation Accuracy (%)", fontsize=14)
    plt.grid(True, which="major", linestyle='-', alpha=0.6)
    plt.grid(True, which="minor", linestyle='--', alpha=0.3)
    plt.legend(fontsize=12, loc='lower center')
    plt.ylim(bottom=0, top=105) 
    
    plt.tight_layout()
    save_filename = "plot_task3_1_robustness.png"
    plt.savefig(os.path.join(RES_ROOT, save_filename), dpi=150)
    plt.close()
    print(f"Saved to: {os.path.join(RES_ROOT, save_filename)}\n")


if __name__ == "__main__":
    # print_ablation_data()
    print("Generating Plot 1: BN Ablation...")
    # plot_bn_ablation()
    plot_hyperparameter_robustness()

