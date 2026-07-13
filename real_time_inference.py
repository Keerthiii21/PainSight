import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np

# Step 1: Load and prepare the model
device = torch.device("cpu")
model = models.mobilenet_v2(pretrained=False)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features=1280, out_features=2)
)
model.load_state_dict(torch.load('model_saved.pth'))
model = model.to(device)
model.eval()  # Set to evaluation mode

# Step 2: Define preprocessing transforms (same as validation in Step 3)
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Step 3: Load Haar Cascade for face detection (pre-trained classifier)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    raise ValueError("Error loading Haar cascade. Check OpenCV installation.")

# Step 4: Real-time inference loop
cap = cv2.VideoCapture(0)  # Open default camera (0); change if multiple cameras
if not cap.isOpened():
    raise ValueError("Could not open camera. Ensure it's connected.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Exiting...")
        break

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        # Extract face region
        face_roi = frame[y:y+h, x:x+w]
        
        # Preprocess face for model
        face_tensor = preprocess(face_roi).unsqueeze(0).to(device)  # Add batch dimension
        
        # Inference
        with torch.no_grad():
            outputs = model(face_tensor)
            _, predicted = torch.max(outputs, 1)
            label = "pain" if predicted.item() == 1 else "no_pain"
            confidence = torch.softmax(outputs, dim=1)[0][predicted].item()
        
        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'{label} ({confidence:.2f})', (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Display the frame
    cv2.imshow('Pain Sight', frame)
    
    # Break loop with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Inference pipeline stopped.")


