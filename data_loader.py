import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

# Step 1: Define transforms for preprocessing and augmentation
# For training: Add flips, rotations, and crops to vary the data
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize to model input size
    transforms.RandomHorizontalFlip(p=0.5),  # 50% chance to flip left-right (faces from different views)
    transforms.RandomRotation(degrees=10),   # Slight rotation for variety
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # Random crop and resize
    transforms.ToTensor(),  # Convert PIL image to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet normalization
])

# For validation: No augmentation, just resize and normalize for clean eval
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Step 2: Custom Dataset class to load images and assign labels
class PainDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): Path to data folder (e.g., 'data/train' with subfolders 'pain' and 'no_pain').
            transform (callable): Transforms to apply to images.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['no_pain', 'pain']  # 0: no_pain, 1: pain
        self.images = []  # List of (image_path, label)
        
        # Walk through subfolders and collect images
        for label_idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append((os.path.join(class_dir, img_name), label_idx))
            else:
                print(f"Warning: Folder {class_dir} not found. Skipping.")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path, label = self.images[idx]
        image = Image.open(img_path).convert('RGB')  # Load and ensure 3 channels (RGB)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label  # Returns tensor image and label (0 or 1)

# Step 3: Function to create data loaders
def get_data_loaders(train_dir='dataset/train', val_dir='dataset/val', batch_size=8):
    """
    Args:
        train_dir (str): Path to training folder.
        val_dir (str): Path to validation folder.
        batch_size (int): Number of images per batch (small for CPU).
    
    Returns:
        train_loader, val_loader: Ready-to-use DataLoaders.
    """
    train_dataset = PainDataset(train_dir, transform=train_transform)
    val_dataset = PainDataset(val_dir, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)  # num_workers=0 for simplicity on CPU
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Loaded {len(train_dataset)} training images and {len(val_dataset)} validation images.")
    return train_loader, val_loader

# Quick test function (run this at the end of your script)
if __name__ == "__main__":
    # Test loading
    train_loader, val_loader = get_data_loaders()
    
    # Visualize one batch (optional, requires matplotlib)
    import matplotlib.pyplot as plt
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    print(f"Batch shape: {images.shape} (batch_size, channels, height, width)")
    print(f"Labels: {labels}")
    
    # Show first image (denormalize for display)
    def denormalize(img):
        img = img.clone().squeeze(0)  # Remove batch dim
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img * std + mean  # Reverse normalization
        img = torch.clamp(img, 0, 1)
        return img
    
    plt.imshow(denormalize(images[0]).permute(1, 2, 0))  # CHW to HWC for plt
    plt.title(f"Sample image, label: {'pain' if labels[0] == 1 else 'no_pain'}")
    plt.show()