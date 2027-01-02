import torch
import os
import matplotlib.pyplot as plt
from evaluate import get_eval_loaders, collect_outputs, ANGLES
from train import select_best_device, NeuralNetwork, HIDDEN_SIZE

def compute_calibration_bins(logits, labels, n_bins=10):
    bin_acc, bin_conf, bin_count = [], [], []
    probs = torch.softmax(logits, dim=1)
    confs, preds = torch.max(probs, dim=1)
    correct = (preds == labels).float()
    bin_edges = torch.linspace(0.0, 1.0, n_bins+1)
    for low, high in zip(bin_edges, bin_edges[1:]):
        mask = (confs > low) & (confs <= high)
        count = mask.sum().item()

        if count > 0:
            bin_acc.append(correct[mask].mean().item())
            bin_conf.append(confs[mask].mean().item())
        else:
            bin_acc.append(0.0)
            bin_conf.append(0.0)
        bin_count.append(count)
    
    return bin_acc, bin_conf, bin_count, bin_edges

def compute_ece(logits, labels, n_bins=10):
    bin_acc, bin_conf, bin_count, bin_edges = compute_calibration_bins(logits, labels, n_bins)
    N = labels.size(0)
    ECE = 0
    for acc, conf, count in zip(bin_acc, bin_conf, bin_count):
        ECE += abs(acc-conf) * count
    ECE /= N
    
    return ECE

def plot_reliability_diagram(logits, labels, title, n_bins=10, save_path=None):
    bin_acc, bin_conf, bin_count, bin_edges = compute_calibration_bins(logits, labels, n_bins)
    ECE = compute_ece(logits, labels, n_bins)
    fig, ax = plt.subplots()
    labeled = False
    for edge, acc, conf, count in zip(bin_edges[:-1], bin_acc, bin_conf, bin_count):
        if count == 0:
            continue
        ax.bar(edge, acc, width=1/n_bins, align="edge", color="#4a80ff", edgecolor="black", linewidth=0.5, label="Accuracy" if not labeled else None)
        ax.bar(edge, abs(conf-acc), width=1/n_bins, bottom=min(acc, conf), align="edge", color="#820000", edgecolor = "black", linewidth=0.5, alpha=0.3, label = "Acc/Conf Gap" if not labeled else None)
        ax.text(edge + 0.05, 0.02, f"n={count}", ha="center", rotation=90, fontsize=8)
        labeled = True
    ax.plot([0,1], [0,1], color="black", linestyle='--', zorder=3, label="Perfect Calibration")
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{title}\nECE = {ECE:.4f}")
    ax.legend()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

def main():
    device = select_best_device()
    model = NeuralNetwork(input_size=784, hidden_size=HIDDEN_SIZE, num_classes=10, dropout_rate=0.0).to(device)
    model.load_state_dict(torch.load("baseline_model.pt", map_location=device, weights_only=True))
    model.eval()
    os.makedirs("figures", exist_ok=True)
    clean, rotated, fashion = get_eval_loaders(batch_size=64, angles=ANGLES)
    all_datasets = (
        [("Clean", clean, True)] +
        [(f"Rot. {angle} deg.", rotate, True) for angle, rotate in zip(ANGLES, rotated)] +
        [("Fashion", fashion, False)]
    )
    for name, dataset, should_print in all_datasets:
        if should_print:
            logits, labels = collect_outputs(model, dataset, device)
            ECE = compute_ece(logits, labels, n_bins=10)
            print(f"{name} ECE: {ECE:.4f}")
            plot_reliability_diagram(logits, labels, f"{name} Reliability Diagram", n_bins=10, save_path=f"./figures/baseline_{name.lower().replace(' ', '_').replace('.', '')}.png")

if __name__ == "__main__":
    main()