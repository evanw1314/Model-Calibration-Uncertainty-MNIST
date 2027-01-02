import torch
import torch.nn as nn
from train import NeuralNetwork, HIDDEN_SIZE, select_best_device, get_dataloaders, set_seed
from evaluate import collect_outputs, get_eval_loaders, ANGLES, return_stats
from eval_metric import compute_ece, plot_reliability_diagram

#1: Temperature Scaling
def fit_temperature(val_logits, val_labels):
    log_temp = nn.Parameter(torch.zeros(1, device=val_logits.device))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp)
        loss = loss_fn(val_logits/temp, val_labels)
        loss.backward()
        return loss
    
    optimizer.step(closure)

    return torch.exp(log_temp).item()

def apply_temperature_scaling(logits, temp):
    return logits/temp

#2: MC Dropout
def enable_dropout(model):
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()

def collect_mc_dropout_outputs(model, loader, device, n_passes=20):
    enable_dropout(model)
    mc_logits = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            mean_probs = []
            for _ in range(n_passes):
                logits = model(images)
                probs = torch.softmax(logits, dim=1)
                mean_probs.append(probs)
            stacked_probs = torch.stack(mean_probs, dim=0)
            mean_probs_t = torch.mean(stacked_probs, dim=0)
            pseudo_logits = torch.log(mean_probs_t.clamp_min(1e-12))
            mc_logits.append(pseudo_logits.cpu())
    return torch.cat(mc_logits, dim=0)

def main():
    device = select_best_device()
    set_seed()
    
    baseline_model = NeuralNetwork(input_size=784, hidden_size=HIDDEN_SIZE, num_classes=10, dropout_rate=0.0).to(device)
    baseline_model.load_state_dict(torch.load("baseline_model.pt", map_location=device, weights_only=True))
    baseline_model.eval()

    dropout_model = NeuralNetwork(input_size=784, hidden_size=HIDDEN_SIZE, num_classes=10, dropout_rate=0.2).to(device)
    dropout_model.load_state_dict(torch.load("dropout_model.pt", map_location=device, weights_only=True))
    dropout_model.eval()
    
    train_loader, val_loader = get_dataloaders()
    val_logits, val_labels = collect_outputs(baseline_model, val_loader, device)
    temp = fit_temperature(val_logits, val_labels)
    print(f"Learned Temp: {temp:.4f}")

    clean_loader, rotated_loader, fashion_loader = get_eval_loaders()

    all_dataloaders = (
        [("Clean", clean_loader, True)] +
        [(f"Rot. {angle} deg.", rotate, True) for angle, rotate in zip(ANGLES, rotated_loader)] +
        [("Fashion", fashion_loader, False)]
    )

    print(f"{'Dataset':<22} | {'Accuracy':>8} | {'Mean Conf':>9} | {'Mean Entropy':>12} | {'ECE':>9}")
    print("-" * 72)

    for name, dataset, compute_accuracy in all_dataloaders:
        
        dropout_model.eval()
        dropout_logits, dropout_labels = collect_outputs(dropout_model, dataset, device)
        logits, labels = collect_outputs(baseline_model, dataset, device)
        scaled_logits = apply_temperature_scaling(logits, temp)
        mc_logits = collect_mc_dropout_outputs(dropout_model, dataset, device, n_passes=20)

        dropout_accuracy, dropout_mean_conf, dropout_mean_pred_entropy = return_stats(dropout_logits, dropout_labels, compute_accuracy)
        accuracy, mean_conf, mean_pred_entropy = return_stats(logits, labels, compute_accuracy)
        temp_acc, temp_conf, temp_mean_pred_entropy = return_stats(scaled_logits, labels, compute_accuracy)
        mc_acc, mc_conf, mc_mean_pred_entropy = return_stats(mc_logits, labels, compute_accuracy)
        
        dropout_acc_str = f"{dropout_accuracy:.4f}" if compute_accuracy else "N/A"
        accuracy_str = f"{accuracy:.4f}" if compute_accuracy else "N/A"
        temp_acc_str = f"{temp_acc:.4f}" if compute_accuracy else "N/A"
        mc_acc_str = f"{mc_acc:.4f}" if compute_accuracy else "N/A"

        dropout_ece = f"{compute_ece(dropout_logits, labels, n_bins=10):>9.4f}" if compute_accuracy else "N/A"
        baseline_ece = f"{compute_ece(logits, labels, n_bins=10):>9.4f}" if compute_accuracy else "N/A"
        temp_ece = f"{compute_ece(scaled_logits, labels, n_bins=10):>9.4f}" if compute_accuracy else "N/A"
        mc_ece = f"{compute_ece(mc_logits, labels, n_bins=10):>9.4f}" if compute_accuracy else "N/A"
        
        if compute_accuracy:
            plot_reliability_diagram(logits, labels, f"{'Baseline ' + name} Reliability Diagram", n_bins=10, save_path=f"./figures/baseline_{name.lower().replace(' ', '_').replace('.', '')}.png")
            plot_reliability_diagram(scaled_logits, labels, f"{'Temperature-Scaled ' + name} Reliability Diagram", n_bins=10, save_path=f"./figures/temp_scaled_{name.lower().replace(' ', '_').replace('.', '')}.png")
            plot_reliability_diagram(dropout_logits, labels, f"{'Dropout ' + name} Reliability Diagram", n_bins=10, save_path=f"./figures/dropout_{name.lower().replace(' ', '_').replace('.', '')}.png")
            plot_reliability_diagram(mc_logits, labels, f"{'MC Dropout ' + name} Reliability Diagram", n_bins=10, save_path=f"./figures/mc_dropout_{name.lower().replace(' ', '_').replace('.', '')}.png")

        print(f"{(name + ' baseline'):<22} | {accuracy_str:>8} | {mean_conf:>9.4f} | {mean_pred_entropy:>12.4f} | {baseline_ece:>9}")
        print(f"{(name + ' dropout'):<22} | {dropout_acc_str:>8} | {dropout_mean_conf:>9.4f} | {dropout_mean_pred_entropy:>12.4f} | {dropout_ece:>9}")
        print(f"{(name+ ' temp'):<22} | {temp_acc_str:>8} | {temp_conf:>9.4f} | {temp_mean_pred_entropy:>12.4f} | {temp_ece:>9}")
        print(f"{(name+ ' mc'):<22} | {mc_acc_str:>8} | {mc_conf:>9.4f} | {mc_mean_pred_entropy:>12.4f} | {mc_ece:>9}")
        print("-" * 72)

if __name__ == "__main__":
    main()