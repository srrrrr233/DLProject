import torch
import torchvision
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os
from phase4_data_aug import BasicFNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = "./experiment/data"
RES_ROOT = "./experiment/Phase4/result"
MODEL_PATH = "./experiment/Phase4/model/massive_aug_best.pth" 
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

def analyze_errors():
    base_transform = torchvision.transforms.ToTensor()
    full_dataset = torchvision.datasets.MNIST(root=DATA_ROOT, train=True, download=True, transform=base_transform)

    _, val_dataset = random_split(full_dataset, [54000, 6000], generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_dataset, batch_size=1000, shuffle=False)

    if not os.path.exists(MODEL_PATH):
        print(f"File not exist: {MODEL_PATH}")
        return
    model = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_images = []
    all_probs = []

    print("Begin inference on validation set")
    with torch.no_grad():
        for images, labels in val_loader:
            images_dev = images.to(device)
            outputs = model(images_dev)
            
            # compute probability with softmax
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_images.extend(images.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_images = np.array(all_images)
    all_probs = np.array(all_probs)

    # ---------------------------------------------------------
    # Fig1: Confusion Matrix
    # ---------------------------------------------------------
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title("Task 4.2: Confusion Matrix (Validation Set)", fontsize=16)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    cm_path = os.path.join(RES_ROOT, "plot_task4_2_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion Matrix saved to {cm_path}")

    # ---------------------------------------------------------
    # Fig2: error sets
    # ---------------------------------------------------------
    cm = confusion_matrix(all_labels, all_preds)
    cm_errors = cm.copy()
    np.fill_diagonal(cm_errors, 0)
    pairs = np.argwhere(cm_errors > 1)

    print(f"detected {len(pairs)} pairs: error>0")

    num_pairs = len(pairs)
    examples_per_row = 5
    fig, axes = plt.subplots(num_pairs, examples_per_row, figsize=(15, 3 * num_pairs))
    plt.suptitle("Task 4.2: Deep Error Analysis (Probabilities of True vs Pred)", fontsize=18, fontweight='bold')

    if num_pairs == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (true_label, pred_label) in enumerate(pairs):
        error_count = cm_errors[true_label, pred_label]
        mask = (all_labels == true_label) & (all_preds == pred_label)
        indices = np.where(mask)[0]
        display_indices = indices[:examples_per_row]
        
        for col_idx in range(examples_per_row):
            ax = axes[row_idx, col_idx]
            if col_idx < len(display_indices):
                idx = display_indices[col_idx]
                img = all_images[idx].squeeze()
                prob_true = all_probs[idx][true_label]
                prob_pred = all_probs[idx][pred_label]
                
                ax.imshow(img, cmap='gray_r')
                ax.set_title(f"T:{true_label}({prob_true:.2f})\nP:{pred_label}({prob_pred:.2f})", fontsize=10)
                if col_idx == 0:
                    ax.set_ylabel(f"Pairs: {true_label}→{pred_label}\n(Total: {error_count})", 
                                 fontsize=11, fontweight='bold', rotation=0, labelpad=50, va='center')
            else:
                ax.axis('off')
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = os.path.join(RES_ROOT, "plot_task4_2_deep_error_analysis.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"deep error sets saved to: {save_path}")

    # ---------------------------------------------------------
    # Fig3: Highlighted Error Cases
    # ---------------------------------------------------------
    fig, axes = plt.subplots(3, 4, figsize=(12, 10))
    plt.suptitle("Task 4.2: Highlighted Error Cases (Topological & Manifold Failures)", fontsize=16, fontweight='bold')

    def get_specific_error(t_label, p_label, nth):
        mask = (all_labels == t_label) & (all_preds == p_label)
        indices = np.where(mask)[0]
        if len(indices) > nth:
            idx = indices[nth]
            return all_images[idx].squeeze(), all_probs[idx][t_label], all_probs[idx][p_label]
        return None, 0.0, 0.0
    def draw_ax(ax, img, t_label, p_label, prob_t, prob_p, row_title=None):
        if img is not None:
            ax.imshow(img, cmap='gray_r')
            ax.set_title(f"T:{t_label} ({prob_t:.2f}) | P:{p_label} ({prob_p:.2f})", fontsize=11)
            if row_title:
                ax.set_ylabel(row_title, fontsize=12, fontweight='bold', rotation=0, labelpad=45, va='center')
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis('off')
    # 4 → 9 
    for i in range(4):
        img, pt, pp = get_specific_error(4, 9, i)
        draw_ax(axes[0, i], img, 4, 9, pt, pp, row_title="4 → 9" if i == 0 else None)

    # 9 → 4
    for i in range(4):
        img, pt, pp = get_specific_error(9, 4, i)
        draw_ax(axes[1, i], img, 9, 4, pt, pp, row_title="9 → 4" if i == 0 else None)

    # 6->0(1), 8->5(1), 9->8(2), 7->2(1)
    specials = [(6, 0, 0), (8, 5, 0), (9, 8, 1), (7, 2, 0)]
    for i, (t, p, nth) in enumerate(specials):
        img, pt, pp = get_specific_error(t, p, nth)
        draw_ax(axes[2, i], img, t, p, pt, pp, row_title="Special\nCases" if i == 0 else None)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    highlight_path = os.path.join(RES_ROOT, "plot_task4_2_highlighted_errors.png")
    plt.savefig(highlight_path, dpi=150)
    plt.close()
    print(f"highlight cases saved to: {highlight_path}")

if __name__ == "__main__":
    analyze_errors()
