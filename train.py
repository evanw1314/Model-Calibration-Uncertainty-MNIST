import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
from torchvision import datasets, transforms

SEED = 923
SECONDARY_SEED = 86
NUM_EPOCHS = 10
BATCH_SIZE = 64
HIDDEN_SIZE = 128

def set_seed(seed=SEED):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

def select_best_device():    
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    else:
        return torch.device("cpu")

class NeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout_rate=0.0):
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_size, num_classes),
        )
    
    def forward(self, x):
        x = self.flatten(x)
        logits = self.network(x)
        return logits

def get_dataloaders(batch_size=BATCH_SIZE, split_seed=SEED, loader_seed=SECONDARY_SEED):
    split_generator = torch.Generator().manual_seed(split_seed)
    loader_generator = torch.Generator().manual_seed(loader_seed)

    transformation_pipeline = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    mnist_dataset = datasets.MNIST(
        root = "./data",
        train=True,
        transform = transformation_pipeline,
        download=True,
    )

    train_set, val_set = random_split(mnist_dataset, [50000, 10000], generator=split_generator)

    train_loader = DataLoader(
        dataset=train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        drop_last=True  
    )

    val_loader = DataLoader(
        dataset=val_set,
        batch_size=batch_size,
    )

    return train_loader, val_loader

def train_model(dropout_rate=0.0, save_path="baseline_model.pt"):
    device = select_best_device()
    set_seed(SEED)

    model = NeuralNetwork(input_size=784, hidden_size=HIDDEN_SIZE, num_classes=10, dropout_rate=dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    train_loader, val_loader = get_dataloaders()

    for epoch in range(NUM_EPOCHS):
        
        model.train()
        training_loss = 0.0
        training_samples = 0
        
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            pred = model(images)
            loss = loss_fn(pred, labels)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * labels.size(0)
            training_samples += labels.size(0)

        model.eval()

        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                val_pred = model(images)
                _, choice = torch.max(val_pred, dim=1)
                total += labels.size(0)
                correct += (choice == labels).sum().item()
                
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Training Loss: {training_loss/training_samples} | Validation Accuracy: {correct/total}")

    torch.save(model.state_dict(), save_path)

def main():
    train_model(dropout_rate=0.0, save_path="baseline_model.pt")
    train_model(dropout_rate=0.2, save_path="dropout_model.pt")

if __name__ == "__main__":
    main()