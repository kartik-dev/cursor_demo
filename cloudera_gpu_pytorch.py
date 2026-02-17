#!/usr/bin/env python3
"""
NVIDIA GPU Training in Cloudera Machine Learning (CML)
======================================================
This script demonstrates how to use NVIDIA GPUs for deep learning in CML.
Uses PyTorch with Fashion MNIST as a Computer Vision example.

CML Setup: When creating a session, select a GPU configuration (e.g., 1 GPU).
"""

# Install dependencies (run once in CML - use %pip in Jupyter/IPython)
# %pip install torch torchvision scikit-learn pandas matplotlib

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report


def check_gpu_availability():
    """Verify NVIDIA GPU is available and print device info."""
    if torch.cuda.is_available():
        print(f"✓ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
        print(f"  GPU Count: {torch.cuda.device_count()}")
        return torch.device("cuda:0")
    else:
        print("⚠ No GPU detected - falling back to CPU")
        return torch.device("cpu")


class FashionCNN(nn.Module):
    """CNN for Fashion MNIST classification."""

    def __init__(self):
        super(FashionCNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc1 = nn.Linear(64 * 6 * 6, 600)
        self.drop = nn.Dropout2d(0.25)
        self.fc2 = nn.Linear(600, 120)
        self.fc3 = nn.Linear(120, 10)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.drop(out)
        out = self.fc2(out)
        out = self.fc3(out)
        return out


def main():
    # 1. Check GPU and set device
    device = check_gpu_availability()

    # 2. Load Fashion MNIST dataset
    transform = transforms.Compose([transforms.ToTensor()])
    train_set = torchvision.datasets.FashionMNIST(
        "./data", download=True, transform=transform
    )
    test_set = torchvision.datasets.FashionMNIST(
        "./data", download=True, train=False, transform=transform
    )

    train_loader = DataLoader(train_set, batch_size=100, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=100, shuffle=False)

    # 3. Create model and move to GPU
    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 4. Train the model (GPU-accelerated)
    num_epochs = 5
    loss_list, accuracy_list = [], []

    print("\nTraining on", device, "...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            # Move data to GPU
            images, labels = images.to(device), labels.to(device)
            images = images.view(-1, 1, 28, 28)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Evaluate on test set
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                images = images.view(-1, 1, 28, 28)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        loss_list.append(running_loss / len(train_loader))
        accuracy_list.append(accuracy)
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {running_loss/len(train_loader):.4f}, Accuracy: {accuracy:.2f}%")

    # 5. Final evaluation and confusion matrix
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            images = images.view(-1, 1, 28, 28)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n" + "=" * 50)
    print("Classification Report:")
    print(classification_report(all_labels, all_preds))
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(loss_list, color="blue")
    ax1.set_title("Training Loss")
    ax2.plot(accuracy_list, color="green")
    ax2.set_title("Test Accuracy")
    plt.tight_layout()
    plt.savefig("training_results.png")
    print("\nTraining plot saved to training_results.png")


if __name__ == "__main__":
    main()
