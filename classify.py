import sys
import os

from matplotlib import pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as transforms
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "./data"
MODEL_DIR = "./model"
MODEL_PATH = os.path.join(MODEL_DIR, "cifar10_model.pth")

BATCH_SIZE = 100
LEARNING_RATE = 0.001
EPOCHS = 10

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

#calculated from the training set
mean = [0.491400808095932, 0.48215898871421814, 0.44653093814849854]
std = [0.24703224003314972, 0.24348513782024384, 0.26158785820007324]

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()

        self.network = nn.Sequential(
            #3 x 32 x 32
            nn.Conv2d(3, 32, 5, stride=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            #32 x 28 x 28

            nn.MaxPool2d(2),
            #32 x 14 x 14

            nn.Conv2d(32, 64, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),

            #64 x 14 x 14

            nn.MaxPool2d(2),
            #64 x 7 x 7

            nn.Conv2d(64, 128, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            #128 x 7 x 7 
            
            nn.MaxPool2d(2),
            #128 x 3 x 3

            nn.Flatten(),

            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(.3),
            nn.Linear(128,10),
        )

    def forward(self, x):
        return self.network(x)

def evaluate(model, test_loader):
    model.eval()

    criterion = nn.CrossEntropyLoss()

    loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss += criterion(outputs, labels).item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total

    return loss / len(test_loader), accuracy


def train():
    train_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=torchvision.transforms.ToTensor()
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=torchvision.transforms.ToTensor()
    )
    train_dataset.transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    test_dataset.transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    model = NeuralNetwork().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    print(f"{'Loop':<8}{'Train Loss':<14}{'Train Acc':<12}{'Test Loss':<14}{'Test Acc':<12}")

    for epoch in range(EPOCHS):

        model.train()

        for images, labels in train_loader:

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_loss, train_accuracy = evaluate(model, train_loader)
        test_loss, test_accuracy = evaluate(model, test_loader)
        print(f"{epoch + 1:<8}{train_loss:<14.4f}{train_accuracy:<12.2f}{test_loss:<14.4f}{test_accuracy:<12.2f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

def test_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    model = NeuralNetwork().to(DEVICE)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    conv1 = model.network[0]
    with torch.no_grad():
        feature_maps = conv1(image_tensor) 

    feature_maps = feature_maps.squeeze(0).cpu().numpy()  # [32, 28, 28]

    for i in range(32):
        plt.subplot(6, 6, i + 1)
        plt.imshow(feature_maps[i], cmap="gray")
        plt.axis("off")

    plt.savefig("CONV_rslt.png", facecolor="black")
    plt.close()

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted = torch.max(probabilities, 1)

    predicted_class = CLASSES[predicted.item()]
    print(predicted_class)

def visualize_conv1(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found: {MODEL_PATH}")
        return
    transforms = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

def main():

    if len(sys.argv) < 2:
        return

    command = sys.argv[1].lower()
    if command == "train":
        train()

    elif command == "test":
        if len(sys.argv) < 3:
            return
        image_path = sys.argv[2]
        test_image(image_path)

if __name__ == "__main__":
    main()
