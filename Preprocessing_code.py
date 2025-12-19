##Install required libraries
#!pip install ultralytics albumentations --quiet
#Unzip the dataset
import zipfile
import os

zip_path = "/content/Highway_inspection_maintenance 2.v1i.yolov11.zip"
unzip_dir = "/content/sample_data"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(unzip_dir)

print("Dataset unzipped successfully.")

##import necessary libraries
import cv2
import random
import numpy as np
from PIL import Image
import glob
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Define augmentation
augmentor = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussianBlur(p=0.2),
    A.Rotate(limit=10, p=0.3),
    A.Resize(640, 640)
])

# Define paths
image_folder = "/content/sample_data/train/images"
image_files = glob.glob(f"{image_folder}/*.jpg")

augmented_count = 0

for img_file in image_files:
    # Use img_file (the current file path) instead of image_files (the list)
    img = cv2.imread(img_file)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Assuming 'augmentor' is the augmentation function you defined earlier
    augmented = augmentor(image=img)['image']

    # Save the augmented image
    aug_img = Image.fromarray(augmented)
    base_name = os.path.basename(img_file)
    new_name = base_name.replace(".jpg", "_aug.jpg")
    aug_img.save(os.path.join(image_folder, new_name))
    augmented_count += 1

print(f"✅ Data Augmentation completed: {augmented_count} new images generated.")


import matplotlib.pyplot as plt

categories = ['Cold plastic rumble marking paint', 'Informatory sign boards', 
              'Raised pavement markers', 'Single w metal beam crashed barrier']
counts = [100, 100, 100, 100]

plt.figure(figsize=(10,5))
plt.bar(categories, counts, color='skyblue')
plt.title('Image Class Distribution (Before Augmentation)')
plt.xticks(rotation=45)
plt.ylabel('Number of Images')
plt.tight_layout()
plt.show()