import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
import os
from data_loader import get_data_loaders  # Reuse your data loader from Step 3

# Step 1: Load model and set up training mode
device = torch.device("cpu")
model = models.mobilenet_v2(pretrained=False)  # Load base model
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features=1280, out_features=2)
)
model.load_state_dict(torch.load('model_feature_extraction.pth'))  # Load from Step 5
# Unfreeze the last few layers of the feature extractor (e.g., last block)
for param in model.features[-1].parameters():  # Unfreeze the last residual block
    param.requires_grad = True
for param in model.features[:-1].parameters():  # Keep earlier layers frozen
    param.requires_grad = False
model = model.to(device)
model.train()  # Set to training mode

# Step 2: Define loss function and optimizer
criterion = nn.CrossEntropyLoss()  # For multi-class classification
optimizer = torch.optim.Adam([
    {'params': model.features[-1].parameters(), 'lr': 0.0001},  # Lower LR for fine-tuning
    {'params': model.classifier.parameters(), 'lr': 0.001}       # Original LR for classifier
])  # Adjust learning rates

# Step 3: Load data (from Step 3)
train_loader, val_loader = get_data_loaders(batch_size=4)  # Smaller batch for CPU

# Step 4: Training loop
num_epochs = 3  # Fewer epochs to avoid overfitting on CPU
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        # Zero the gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Stats
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        if (i + 1) % 10 == 0:  # Print every 10 batches
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}], Loss: {running_loss/(i+1):.4f}, Accuracy: {100 * correct/total:.2f}%')
    
    # Validation (optional, quick check)
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    print(f'Validation Accuracy: {100 * val_correct/val_total:.2f}%')

# Step 5: Save the fine-tuned model
torch.save(model.state_dict(), 'model_fine_tuned.pth')
print("Fine-tuning complete! Model saved as 'model_fine_tuned.pth'.")