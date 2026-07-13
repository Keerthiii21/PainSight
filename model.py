import torch
import torch.nn as nn
from torchvision import models

# Step 1: Load pre-trained MobileNetV2
model = models.mobilenet_v2(pretrained=True)

# Step 2: Freeze the feature extraction layers (keep pre-trained weights)
for param in model.features.parameters():
    param.requires_grad = False

# Step 3: Modify the classifier for 2 classes (pain/no_pain)
# Original classifier is for 1000 ImageNet classes; replace it
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),  # Dropout to prevent overfitting
    nn.Linear(in_features=1280, out_features=2)  # 1280 is MobileNetV2's output size, 2 for our classes
)

# Step 4: Move to CPU and set to evaluation mode (we'll train it next)
device = torch.device("cpu")
model = model.to(device)
model.eval()

# Step 5: Print model summary (optional, requires torchinfo if installed)
try:
    from torchinfo import summary
    summary(model, input_size=(1, 3, 224, 224))  # Batch of 1, 3 channels, 224x224
except ImportError:
    print("Install torchinfo with 'pip install torchinfo' for model summary.")

# Save the model architecture (optional, for later loading)
torch.save(model.state_dict(), 'model_initial.pth')

print("Model built and saved as 'model_initial.pth'. Ready for training!")