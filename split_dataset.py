import os
import shutil
from sklearn.model_selection import train_test_split

# Path to your original dataset
DATASET_DIR = "data"
TRAIN_DIR = "data_train"
TEST_DIR = "data_test"

# Create directories
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

# Loop through each person
for person in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_path):
        continue

    images = [f for f in os.listdir(person_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    train_imgs, test_imgs = train_test_split(images, test_size=0.2, random_state=42)

    # Copy training images
    train_person_dir = os.path.join(TRAIN_DIR, person)
    os.makedirs(train_person_dir, exist_ok=True)
    for img in train_imgs:
        shutil.copy(os.path.join(person_path, img), os.path.join(train_person_dir, img))

    # Copy test images
    test_person_dir = os.path.join(TEST_DIR, person)
    os.makedirs(test_person_dir, exist_ok=True)
    for img in test_imgs:
        shutil.copy(os.path.join(person_path, img), os.path.join(test_person_dir, img))

print("✅ Dataset split completed!")
