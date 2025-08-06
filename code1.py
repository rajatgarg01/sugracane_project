import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import optuna
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torchvision
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader,random_split,Dataset
import seaborn as sns
from PIL import Image
import mlflow
import mlflow.pytorch

# DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load your data loaders (must be defined outside this script)
# train_loader, val_loader, test_loader, class_names, num_classes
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


def train_model(model, criterion, optimizer, epochs=5):
    model.train()
    for epoch in range(epochs):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in DataLoader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    return acc

def evaluate_model(model):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print(classification_report(y_true, y_pred, target_names=class_names))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    return accuracy_score(y_true, y_pred)

def show_misclassified(model):
    model.eval()
    import numpy as np
    import torchvision

    misclassified = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            for i in range(len(labels)):
                if preds[i] != labels[i]:
                    misclassified.append((inputs[i].cpu(), preds[i].cpu(), labels[i].cpu()))

    print(f"Total Misclassified Images: {len(misclassified)}")
    if misclassified:
        fig, axs = plt.subplots(1, min(5, len(misclassified)), figsize=(15, 4))
        for i, (img, pred, true) in enumerate(misclassified[:5]):
            axs[i].imshow(torchvision.transforms.ToPILImage()(img))
            axs[i].set_title(f"P: {class_names[pred]}\nT: {class_names[true]}")
            axs[i].axis('off')
        plt.show()

def objective(trial):
    model_name = trial.suggest_categorical("model", ["resnet18", "resnet50", "efficientnet_b0"])
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    freeze = trial.suggest_categorical("freeze", [True, False])
    optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "SGD"])

    if model_name == "resnet18":
        model = models.resnet18(pretrained=True)
        if freeze:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        params = model.fc.parameters()

    elif model_name == "resnet50":
        model = models.resnet50(pretrained=True)
        if freeze:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        params = model.fc.parameters()

    elif model_name == "efficientnet_b0":
        from torchvision.models import efficientnet_b0
        model = efficientnet_b0(pretrained=True)
        if freeze:
            for param in model.parameters():
                param.requires_grad = False
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        params = model.classifier[1].parameters()

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(params, lr=lr) if optimizer_name == "Adam" else optim.SGD(params, lr=lr)

    with mlflow.start_run():
        mlflow.log_params({
            "model": model_name,
            "lr": lr,
            "freeze": freeze,
            "optimizer": optimizer_name
        })

        acc = train_model(model, criterion, optimizer, epochs=5)
        mlflow.log_metric("val_accuracy", acc)

    return acc

if __name__ == "__main__":
    mlflow.set_experiment("AutoMLflow_Ensemble")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)

    print("\nBest trial:")
    print(study.best_trial)
    print("\nBest parameters:")
    print(study.best_trial.params)
