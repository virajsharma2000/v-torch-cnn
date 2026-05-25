import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from datasets import load_dataset

class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(x)

# 1. Properly save the shuffled dataset object
ds = load_dataset("svhn", 'cropped_digits')['train']
ds = ds.shuffle(seed=46)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
digit_classifier = DigitClassifier().to(device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4377, 0.4438, 0.4728], std=[0.1980, 0.2010, 0.1970])
])

# Bumped LR slightly since BatchNorm allows for faster training steps
optimizer = optim.Adam(digit_classifier.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

epochs = 10 
batch_size = 100
total_samples = len(ds) # Use the whole dataset instead of stopping at 10,000

for e in range(epochs):
    digit_classifier.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for b in range(0, total_samples, batch_size):
        batch = ds[b:b + batch_size]
        if not batch['image']: 
            continue

        # Force RGB conversion to handle any alpha channel edge cases
        pytorch_tensor_image = torch.stack([transform(image.convert("RGB")) for image in batch['image']]).to(device)

        labels = torch.tensor(batch['label'])
        labels[labels == 10] = 0  # Re-map label 10 to 0
        labels = labels.to(device)
        
        optimizer.zero_grad()
        y_pred = digit_classifier(pytorch_tensor_image)
        loss = criterion(y_pred, labels)
        loss.backward()
        optimizer.step()

        # Track accuracy metrics during training
        running_loss += loss.item() * pytorch_tensor_image.size(0)
        predictions = torch.argmax(y_pred, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100
    print(f"Epoch {e + 1}/{epochs} - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

torch.save(digit_classifier.state_dict(), 'digit_classifier_weights.pth')
