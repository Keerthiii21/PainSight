# PainSight: AI-Powered Syringe Infusion Pump Using Real-Time Pain Detection

## Overview

PainSight is an AI-assisted syringe infusion pump designed to improve patient safety by monitoring facial expressions in real time and automatically controlling the infusion pump based on the detected pain level.

The system combines **Computer Vision**, **Deep Learning**, **Embedded Systems**, and **Arduino-based motor control** to create an intelligent healthcare prototype. A webcam continuously captures the patient's facial expressions, a fine-tuned MobileNetV2 model classifies the expression as **Pain** or **No Pain**, and the prediction is transmitted to an Arduino through serial communication to control a stepper motor-driven syringe infusion pump.

This project demonstrates how artificial intelligence can assist healthcare professionals by providing continuous patient monitoring and automated infusion control.

---

## Features

* Real-time facial pain detection using a webcam
* Transfer learning with MobileNetV2
* Face detection using OpenCV Haar Cascade
* Live prediction with confidence score
* Arduino serial communication
* Automatic syringe infusion pump control
* Stepper motor control using A4988 driver
* CPU-compatible inference
* Modular architecture for easy expansion

---

## System Architecture

```
Webcam
   │
   ▼
OpenCV Face Detection
   │
   ▼
Face Preprocessing
   │
   ▼
MobileNetV2 Pain Classification
   │
   ▼
Pain / No Pain Prediction
   │
   ▼
Serial Communication
   │
   ▼
Arduino UNO
   │
   ▼
A4988 Driver
   │
   ▼
Stepper Motor
   │
   ▼
Syringe Infusion Pump
```

---

## Technologies Used

### Programming Languages

* Python
* Arduino C++

### Deep Learning

* PyTorch
* Torchvision

### Computer Vision

* OpenCV

### Hardware

* Arduino Uno
* A4988 Stepper Motor Driver
* NEMA 17 Stepper Motor
* Syringe Infusion Pump Prototype
* USB Webcam

### Libraries

* NumPy
* Pillow
* PySerial

---

## Project Structure

```
PainSight/
│
├── model_saved.pth
├── pain_detection_interface.py
├── PainSight_Pump_Controller.ino
├── requirements.txt
├── README.md
└── assets/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/PainSight.git
```

Move into the project directory:

```bash
cd PainSight
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Hardware Setup

Connect the components as follows:

| Component | Arduino |
| --------- | ------- |
| STEP      | D3      |
| DIR       | D2      |
| ENABLE    | D5      |

The A4988 driver controls the NEMA17 stepper motor, which drives the syringe infusion mechanism.

Upload the Arduino sketch:

```
PainSight_Pump_Controller.ino
```

---

## Running the Project

1. Upload the Arduino code to the Arduino Uno.
2. Connect the Arduino to the computer.
3. Update the COM port inside `pain_detection_interface.py`.

Example:

```python
arduino = serial.Serial("COM3",9600)
```

4. Ensure `model_saved.pth` is present in the project directory.

5. Run the application:

```bash
python pain_detection_interface.py
```

6. Press **Q** to exit.

---

## How It Works

1. The webcam continuously captures video frames.
2. OpenCV detects the patient's face.
3. The detected face is resized and normalized.
4. MobileNetV2 predicts whether the patient is experiencing pain.
5. The prediction is sent to the Arduino via serial communication.
6. The Arduino controls the syringe infusion pump:

   * **Pain (1):** Pump stops.
   * **No Pain (0):** Pump continues operation.
7. The prediction and confidence score are displayed on the live video feed.

---

## Future Improvements

* Multi-level pain severity estimation
* Support for multiple patients
* Wireless IoT monitoring
* Medical database integration
* Cloud dashboard for healthcare providers
* Patient history logging
* Edge AI deployment using Raspberry Pi
* Medical-grade facial landmark detection

---

## Disclaimer

This project is intended solely for educational, research, and prototype development purposes. It is **not** a certified medical device and should **not** be used for clinical diagnosis or patient treatment without appropriate medical validation and regulatory approval.

---

## Author

**Nidhi Iliger**

Electronics and Communication Engineering

Artificial Intelligence • Machine Learning • Embedded Systems • Computer Vision

---

## License

This project is released under the MIT License.
