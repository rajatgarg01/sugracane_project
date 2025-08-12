import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import efficientnet_b0
from PIL import Image

# ---------- Setup ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# List of class names in the same order as during training
class_names = ["Colk-12209", "Colk-14201", "Colk-15466", "Colk-16466", "Colk-16470", "Colk-94184"]
num_classes = len(class_names)

# ---------- Define Preprocessing ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ---------- Load Models ----------

# ResNet18
resnet18 = models.resnet18(pretrained=False)
resnet18.fc = nn.Linear(resnet18.fc.in_features, num_classes)
resnet18.load_state_dict(torch.load("resnet18_final1.pth", map_location=device))
resnet18 = resnet18.to(device)
resnet18.eval()

# ResNet50
resnet50 = models.resnet50(pretrained=False)
resnet50.fc = nn.Linear(resnet50.fc.in_features, num_classes)
resnet50.load_state_dict(torch.load("resnet50_final1.pth", map_location=device))
resnet50 = resnet50.to(device)
resnet50.eval()

# EfficientNet-B0
effnet = efficientnet_b0(pretrained=False)
effnet.classifier[1] = nn.Linear(effnet.classifier[1].in_features, num_classes)
effnet.load_state_dict(torch.load("efficientnet_b0_final1.pth", map_location=device))
effnet = effnet.to(device)
effnet.eval()

# ---------- Define Inference Function ----------
def predict_breed(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        pred18 = torch.argmax(resnet18(input_tensor), dim=1).item()
        pred50 = torch.argmax(resnet50(input_tensor), dim=1).item()
        predeff = torch.argmax(effnet(input_tensor), dim=1).item()

    print(f"ResNet18 predicts: {class_names[pred18]}")
    print(f"ResNet50 predicts: {class_names[pred50]}")
    print(f"EfficientNet-B0 predicts: {class_names[predeff]}")

    # Priority ensemble logic: ResNet18 > ResNet50 > EfficientNet
    if pred18 == pred50 or pred18 == predeff:
        final = pred18
    elif pred50 == predeff:
        final = pred50
    else:
        final = pred18  # Default to ResNet18

    print(f"\n🧠 Final Prediction (Ensemble): {class_names[final]}")
    return class_names[final]

# ---------- Run Prediction ----------
image_path = "your_image.jpg"  # Replace with your image file path
predict_breed(image_path)
