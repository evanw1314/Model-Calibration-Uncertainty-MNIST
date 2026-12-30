import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from train import NeuralNetwork, HIDDEN_SIZE, select_best_device

ANGLES = [15, 30, 45, 60, 90]

def collect_outputs(model, loader, device):
    logits_list, labels_list = [], []
    with torch.no_grad():
        
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits_list.append(model(images).cpu())
            labels_list.append(labels.cpu())

        all_logits = torch.cat(logits_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)

        return all_logits, all_labels

def return_stats(logits, labels, compute_accuracy=True):

    probs = torch.softmax(logits, dim=1)
    confs, preds = torch.max(probs, dim=1)
    
    accuracy = ((preds == labels).float().mean().item()) if compute_accuracy else None
    mean_conf = confs.mean().item()
    mean_pred_entropy = (probs * -torch.log(probs.clamp_min(1e-12))).sum(dim=1).mean().item()

    return accuracy, mean_conf, mean_pred_entropy

def get_eval_loaders(batch_size=64, angles=ANGLES):

    clean_transformation_pipeline = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,),(0.3081,))
    ])

    clean_mnist = datasets.MNIST(
        root="./data",
        train=False,
        transform=clean_transformation_pipeline,
        download=True
    )

    rotated_mnists = [
        datasets.MNIST(
            root="./data",
            train=False,
            transform=transforms.Compose([
                transforms.RandomRotation((angle, angle)),
                transforms.ToTensor(),
                transforms.Normalize((0.1307,),(0.3081,))
            ]),
            download=True
        )
        for angle in angles
    ]

    fashion_mnist = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=clean_transformation_pipeline
    )

    clean_mnist_dataloader = DataLoader(
        clean_mnist,
        batch_size=batch_size,
        shuffle=False
    )
    rotated_mnist_dataloaders = [
        DataLoader(
            rotated_mnist,
            batch_size=batch_size,
            shuffle=False
        ) 
        for rotated_mnist in rotated_mnists
    ]
    fashion_mnist_dataloader = DataLoader(
        fashion_mnist,
        batch_size=batch_size,
        shuffle=False
    )
    return clean_mnist_dataloader, rotated_mnist_dataloaders, fashion_mnist_dataloader

def main():

    device = select_best_device()

    model = NeuralNetwork(input_size=784, hidden_size=HIDDEN_SIZE, num_classes=10, dropout_rate=0.0).to(device)

    model.load_state_dict(torch.load("baseline_model.pt", map_location=device, weights_only=True))
    model.eval()

    clean_mnist_dataloader, rotated_mnist_dataloaders, fashion_mnist_dataloader = get_eval_loaders(batch_size=64, angles=ANGLES)
    
    all_dataloaders = (
        [("MNIST (clean)", clean_mnist_dataloader, True)] +
        [(f"MNIST (rot {angle} deg.)", loader, True) for angle, loader in zip(ANGLES, rotated_mnist_dataloaders)] +
        [("Fashion MNIST", fashion_mnist_dataloader, False)]
    )

    print(f"{'Dataset':<22} | {'Accuracy':>8} | {'Mean Conf':>9} | {'Mean Entropy':>12}")
    print("-" * 60)

    for name, loader, compute_accuracy in all_dataloaders:
        logits, labels = collect_outputs(model, loader, device)
        accuracy, mean_conf, mean_pred_entropy = return_stats(logits, labels, compute_accuracy)
        accuracy_str = f"{accuracy:.4f}" if compute_accuracy else "N/A"
        print(f"{name:<22} | {accuracy_str:>8} | {mean_conf:>9.4f} | {mean_pred_entropy:>12.4f}")

if __name__ == "__main__":
    main()