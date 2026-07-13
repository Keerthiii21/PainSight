import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import serial
import time

# -----------------------------
# Connect to Arduino
# -----------------------------
arduino = serial.Serial("COM3", 9600)   # Change COM3 to your Arduino Port
time.sleep(2)

# -----------------------------
# Step 1: Load and prepare the model
# -----------------------------
device = torch.device("cpu")

model = models.mobilenet_v2(pretrained=False)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features=1280, out_features=2)
)

model.load_state_dict(torch.load("model_saved.pth", map_location=device))
model = model.to(device)
model.eval()

# -----------------------------
# Step 2: Define preprocessing transforms
# -----------------------------
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# Step 3: Load Haar Cascade
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise ValueError("Error loading Haar Cascade.")

# -----------------------------
# Step 4: Open Camera
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise ValueError("Could not open camera.")

# -----------------------------
# Step 5: Real-time Inference
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:

        # Extract face
        face_roi = frame[y:y+h, x:x+w]

        # Preprocess
        face_tensor = preprocess(face_roi).unsqueeze(0).to(device)

        # Prediction
        with torch.no_grad():

            outputs = model(face_tensor)

            _, predicted = torch.max(outputs, 1)

            label = "pain" if predicted.item() == 1 else "no_pain"

            confidence = torch.softmax(outputs, dim=1)[0][predicted].item()

            # -----------------------------
            # Send to Arduino
            # -----------------------------
            if predicted.item() == 1:
                arduino.write(b'1')      # Pain
            else:
                arduino.write(b'0')      # No Pain

        # Draw Results
        cv2.rectangle(frame,
                      (x, y),
                      (x + w, y + h),
                      (255, 0, 0),
                      2)

        cv2.putText(
            frame,
            f"{label} ({confidence:.2f})",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 0),
            2
        )

    cv2.imshow("Pain Sight", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
arduino.close()
cv2.destroyAllWindows()

print("Inference pipeline stopped.")