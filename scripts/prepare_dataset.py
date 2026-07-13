import pandas as pd
import numpy as np
from PIL import Image
import os

# Load the CSV
data = pd.read_csv('fer2013.csv')
os.makedirs('../dataset/train/pain', exist_ok=True)
os.makedirs('../dataset/train/no_pain', exist_ok=True)
os.makedirs('../dataset/val/pain', exist_ok=True)
os.makedirs('../dataset/val/no_pain', exist_ok=True)

# Take first 100 rows as a small test set (adjust as needed)
for index, row in data.head(100).iterrows():
    pixels = np.array(row['pixels'].split(), dtype='uint8')
    img = pixels.reshape(48, 48)
    img = Image.fromarray(img)
    emotion = int(row['emotion'])
    # Pain-like: disgust (1) or sad (4)
    if emotion in [1, 4]:
        folder = 'pain'
    # No-pain: neutral (6)
    elif emotion == 6:
        folder = 'no_pain'
    else:
        continue  # Skip other emotions
    # Split 80% train, 20% val
    if index < 80:
        path = f'dataset/train/{folder}/img_{index}.png'
    else:
        path = f'dataset/val/{folder}/img_{index}.png'
    img.save(path)
print("Dataset prepared with 100 images!")