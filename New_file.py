# SUGARCANE BREED CLASSIFICATION PROJEC
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader,random_split,Dataset
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from PIL import Image
import mlflow
import mlflow.pytorch
from datetime import datetime

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Mean and STD for normalization (ImageNet)
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

# Set fixed random seed
generator = torch.Generator().manual_seed(42)

# Transforms
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# Load the full dataset from folder
dataset_root = r"D:\sugarcane_project\BG-white photos" # Replace with actual folder name
full_dataset = datasets.ImageFolder(dataset_root)

# Define split ratio
train_ratio = 0.8
train_size = int(train_ratio * len(full_dataset))
test_size = len(full_dataset) - train_size

# Split the dataset
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size],generator=generator)

# Create data loaders
#train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# Dataset paths
#train_path = "/content/train"
#test_path = "/content/test"

# Load datasets
#train_data = datasets.ImageFolder(train_dataset, transform=train_transforms)
#test_data = datasets.ImageFolder(test_dataset, transform=test_transforms)

# DataLoaders
#train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
#test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

# Class Names
#class_names = train_data.classes
#num_classes = len(class_names)
# Wrapper class to apply transforms to subsets
class CustomDataset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.subset)

# Apply transforms to each subset
train_dataset = CustomDataset(train_dataset, train_transforms)
test_dataset = CustomDataset(test_dataset, test_transforms)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# Class names
class_names = full_dataset.classes
num_classes = len(class_names)


# Function to plot sample augmented images
def show_augmented_images():
    images, labels = next(iter(train_loader))
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for i in range(5):
        img = images[i].permute(1, 2, 0).numpy() * std + mean
        img = np.clip(img, 0, 1)
        axes[i].imshow(img)
        axes[i].set_title(class_names[labels[i]])
        axes[i].axis('off')
    plt.show()

# Function to train model
def train_model(model, criterion, optimizer, epochs=10):
    model.train()
    train_losses = []
    for epoch in range(epochs):
        running_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        train_losses.append(avg_loss)
    return train_losses

# Function to evaluate model
def evaluate_model(model):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    return y_true, y_pred

# Function to show misclassified images
def show_misclassified(model, y_true, y_pred):
    model.eval()
    misclassified = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            for img, label, pred in zip(inputs, labels, preds):
                if label != pred:
                    misclassified.append((img.cpu(), label.cpu(), pred.cpu()))

    for img, label, pred in misclassified[:10]:
        img = img.permute(1, 2, 0).numpy() * std + mean
        img = np.clip(img, 0, 1)
        plt.imshow(img)
        plt.title(f"True: {class_names[label]} | Pred: {class_names[pred]}")
        plt.axis('off')
        plt.show()

def log_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Greens")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    # Save and log
    filename = f"{title.replace(' ', '_').lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(filename)
    mlflow.log_artifact(filename)
    plt.close()

# --------------------- MODELS ------------------------ #
mlflow.set_experiment("AutoMLflow_Ensemble")

mlflow.pytorch.autolog()  # Γ£à Enable autologging

# Load pretrained ResNet18
with mlflow.start_run(run_name="ResNet18"):
    resnet18 = models.resnet18(pretrained=True)
    for param in resnet18.parameters():
        param.requires_grad = False
    resnet18.fc = nn.Linear(resnet18.fc.in_features, num_classes)
    resnet18 = resnet18.to(device)

    # Train ResNet18
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(resnet18.fc.parameters(), lr=0.001)
    print("Training ResNet18...")
    resnet18_losses = train_model(resnet18, criterion, optimizer, epochs=100)

    # Evaluate ResNet18
    y_true18, y_pred18 = evaluate_model(resnet18)

    # Show misclassified for ResNet18
    show_misclassified(resnet18, y_true18, y_pred18)
    mlflow.pytorch.log_model(resnet18, "resnet18_model")
    log_confusion_matrix(y_true18, y_pred18, class_names, title="ResNet18 Confusion Matrix")



# ---------------------- EfficientNet ------------------------- #
from torchvision.models import efficientnet_b0
with mlflow.start_run(run_name="EfficientNet-B0"):
    effnet = efficientnet_b0(pretrained=True)
    for param in effnet.parameters():
        param.requires_grad = False
    effnet.classifier[1] = nn.Linear(effnet.classifier[1].in_features, num_classes)
    effnet = effnet.to(device)

    optimizer = torch.optim.Adam(effnet.classifier[1].parameters(), lr=0.001)
    print("\nTraining EfficientNet-B0...")
    effnet_losses = train_model(effnet, criterion, optimizer, epochs=100)

    y_true_eff, y_pred_eff = evaluate_model(effnet)
    show_misclassified(effnet, y_true_eff, y_pred_eff)
    mlflow.pytorch.log_model(effnet, "effnet_model")
    log_confusion_matrix(y_true_eff, y_pred_eff, class_names, title="effnet Confusion Matrix")


# ---------------------- ResNet50 ------------------------- #
with mlflow.start_run(run_name="ResNet50"):

    resnet50 = models.resnet50(pretrained=True)
    for param in resnet50.parameters():
        param.requires_grad = False
    resnet50.fc = nn.Linear(resnet50.fc.in_features, num_classes)
    resnet50 = resnet50.to(device)

    optimizer = torch.optim.Adam(resnet50.fc.parameters(), lr=0.001)
    print("\nTraining ResNet50...")
    resnet50_losses = train_model(resnet50, criterion, optimizer, epochs=100)

    y_true50, y_pred50 = evaluate_model(resnet50)
    show_misclassified(resnet50, y_true50, y_pred50)
    mlflow.pytorch.log_model(resnet50, "resnet50_model")
    log_confusion_matrix(y_true50, y_pred50, class_names, title="ResNet50 Confusion Matrix")


# ---------------------- Ensemble by Priority ------------------------- #
with mlflow.start_run(run_name="Ensemble"):
    def ensemble_predict_priority(inputs):
        res18_preds = torch.argmax(resnet18(inputs), dim=1)
        res50_preds = torch.argmax(resnet50(inputs), dim=1)
        eff_preds   = torch.argmax(effnet(inputs), dim=1)
        
        final_preds = []
        for r18, r50, eff in zip(res18_preds, res50_preds, eff_preds):
            # Priority: ResNet18 > ResNet50 > EfficientNet
            if r18 == r50:
                final_preds.append(r18)
            elif r18 == eff:
                final_preds.append(r18)
            elif r50 == eff:
                final_preds.append(r50)
            else:
                final_preds.append(r18)  # Default to ResNet18
        return torch.tensor(final_preds)

    # Evaluate ensemble
    print("\nEvaluating Ensemble Model...")
    ensemble_preds, true_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            ensemble_output = ensemble_predict_priority(inputs)
            ensemble_preds.extend(ensemble_output.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    print("\nEnsemble Classification Report:")
    print(classification_report(true_labels, ensemble_preds, target_names=class_names))

    cm = confusion_matrix(true_labels, ensemble_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Greens")
    plt.title("Ensemble Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# Save final ensemble backbone models
torch.save(resnet18.state_dict(), "resnet18_final1.pth")
torch.save(effnet.state_dict(), "efficientnet_b0_final1.pth")
torch.save(resnet50.state_dict(), "resnet50_final1.pth")
