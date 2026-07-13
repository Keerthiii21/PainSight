
# PainSight: AI-Based Real-Time Pain Detection and Smart Pain Management System

## Overview

PainSight is an AI-powered pain detection and monitoring system that combines computer vision, deep learning, and embedded hardware to identify pain from facial expressions in real time. The system is designed to assist caregivers and healthcare professionals by automatically detecting pain levels and triggering a smart pain management mechanism.

The project integrates facial expression analysis with a hardware-controlled pump system, demonstrating the practical application of artificial intelligence in healthcare.

---

## Features

- Real-time facial pain detection using deep learning
- Pain vs. No-Pain facial expression classification
- Multiple training strategies including feature extraction and fine-tuning
- Hardware integration using Arduino
- Automated pain management trigger
- Dataset preparation and preprocessing scripts
- Model saving and loading functionality
- Real-time inference support

---

## Tech Stack

### Programming Languages
- Python
- Arduino (C++)

### Libraries & Frameworks
- PyTorch
- Torchvision
- OpenCV
- NumPy

### Hardware
- Arduino
- Smart Pump Controller

---

## Project Structure

```
PainSight
│
├── dataset/
│   ├── train/
│   └── val/
│
├── scripts/
│   ├── prepare_dataset.py
│   └── test.py
│
├── model.py
├── data_loader.py
├── train_feature_extraction.py
├── train_fine_tuning.py
├── real_time_inference.py
├── real_with_hardware.py
├── save_load_model.py
├── PainSight_Pump_Controller.ino
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/Keerthiii21/PainSight.git
```

Navigate to the project directory

```bash
cd PainSight
```

Install dependencies

```bash
pip install -r requirement.txt
```

---

## Dataset

The project uses facial expression images categorized into:

- Pain
- No Pain

Dataset is divided into:

- Training Set
- Validation Set

---

## Model Training

### Feature Extraction

```bash
python train_feature_extraction.py
```

### Fine Tuning

```bash
python train_fine_tuning.py
```

---

## Real-Time Inference

Run the AI model using:

```bash
python real_time_inference.py
```

For hardware-assisted inference:

```bash
python real_with_hardware.py
```

---

## Hardware Integration

PainSight integrates with an Arduino-based smart pump controller.

When the AI model detects pain beyond a predefined threshold, the system can communicate with the controller to activate the connected hardware.

---

## Future Improvements

- Mobile application integration
- Cloud-based patient monitoring
- Pain severity estimation (Low, Medium, High)
- Web dashboard for caregivers
- Electronic Health Record (EHR) integration
- IoT-enabled remote monitoring

---

## Applications

- Hospitals
- Elderly care
- ICU patient monitoring
- Home healthcare
- Rehabilitation centers
- Assistive healthcare systems

---

## Author

**Keerthi Chandrashekhar**

- GitHub: https://github.com/Keerthiii21
- LinkedIn: https://www.linkedin.com/in/keerthi-chandrashekhar21/

---

## License

This project is intended for educational and research purposes.
