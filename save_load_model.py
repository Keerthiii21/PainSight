import torch
import torch.nn as nn
from torchvision import models

# Step 1: Define the model architecture (must match the trained model)
device = torch.device("cpu")
model = models.mobilenet_v2(pretrained=False)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features=1280, out_features=2)
)

# Step 2: Load the saved state dictionary (e.g., from Step 5 or 6)
# Use the model from the latest training phase you completed
model_path = 'model_feature_extraction.pth'  # Or 'model_fine_tuned.pth' if you did Step 6
model.load_state_dict(torch.load(model_path))
model = model.to(device)
model.eval()  # Set to evaluation mode for inference

# Step 3: Save the model (if you want to re-save with a new name)
save_path = 'model_saved.pth'
torch.save(model.state_dict(), save_path)
print(f"Model saved as {save_path}")

# Step 4: Verify loading (optional test)
# Load into a new instance to confirm it works
new_model = models.mobilenet_v2(pretrained=False)
new_model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features=1280, out_features=2)
)
new_model.load_state_dict(torch.load(save_path))
new_model = new_model.to(device)
new_model.eval()
print("Model loaded successfully into a new instance!")