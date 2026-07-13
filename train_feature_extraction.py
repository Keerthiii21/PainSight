import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
import os
from data_loader import get_data_loaders  # Reuse your data loader from Step 3

# Step 1: Load model and set up training mode
device = torch.device("cpu")
model = models.mobilenet_v2(pretrained=False)  # Load base model
# Modify the classifier to match the saved architecture (2 outputs)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features=1280, out_features=2)
)
# Load the saved state dictionary
model.load_state_dict(torch.load('model_initial.pth'))  # Load your saved architecture
for param in model.features.parameters():
    param.requires_grad = False  # Keep feature layers frozen
model = model.to(device)
model.train()  # Set to training mode

# Step 2: Define loss function and optimizer
criterion = nn.CrossEntropyLoss()  # For multi-class classification
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)  # Only train classifier

# Step 3: Load data (from Step 3)
train_loader, val_loader = get_data_loaders(batch_size=8)

# Step 4: Training loop
num_epochs = 5  # Small number for CPU, adjust based on performance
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

# Step 5: Save the trained model
torch.save(model.state_dict(), 'model_feature_extraction.pth')
print("Training complete! Model saved as 'model_feature_extraction.pth'.")