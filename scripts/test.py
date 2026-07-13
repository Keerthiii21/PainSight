# Import the key libraries to test if they're installed
import torch  # For neural networks (MobileNetV2)
import torchvision  # For image datasets and models
import cv2  # For camera input and face detection
from PIL import Image  # For image handling (Pillow)
import serial  # For Arduino communication

# Print success messages with versions
print("Setup is ready! 🎉")
print("PyTorch version:", torch.__version__)  # e.g., 2.4.1 (latest for Python 3.13)
print("Torchvision version:", torchvision.__version__)  # e.g., 0.19.1
print("OpenCV, Pillow, and PySerial are installed successfully.")
print("CPU mode confirmed:", not torch.cuda.is_available())  # True for CPU-only