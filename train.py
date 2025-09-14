import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# --- Құрылғы ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --- Папка жолдары ---
train_dir = "data/train"
val_dir = "data/val"

# --- Трансформациялар ---
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- Деректер ---
train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# --- Модель ---
num_classes = 4
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# --- Loss & Optimizer ---
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# --- Training ---
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        # One-hot encoding
        labels_onehot = torch.zeros(labels.size(0), num_classes).to(device)
        labels_onehot.scatter_(1, labels.view(-1,1), 1)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels_onehot)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Эпоха {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")

# --- Модельді сақтау ---
torch.save(model.state_dict(), "best_model_multilabel.pth")
print("Модель сақталды: best_model_multilabel.pth")