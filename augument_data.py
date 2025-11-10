import cv2
import os
import albumentations as A

TRAIN_DIR = "data_train"
AUGMENTED_DIR = "data_train_augmented"

os.makedirs(AUGMENTED_DIR, exist_ok=True)

# Define augmentation pipeline
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=20, p=0.8),
    A.RandomBrightnessContrast(p=0.5),
    A.RandomScale(scale_limit=0.2, p=0.5)
])

for person in os.listdir(TRAIN_DIR):
    person_path = os.path.join(TRAIN_DIR, person)
    aug_person_path = os.path.join(AUGMENTED_DIR, person)
    os.makedirs(aug_person_path, exist_ok=True)

    for img_file in os.listdir(person_path):
        img_path = os.path.join(person_path, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        cv2.imwrite(os.path.join(aug_person_path, img_file), img)

        for i in range(3):
            aug = transform(image=img)
            aug_img = aug["image"]
            base_name = os.path.splitext(img_file)[0]
            cv2.imwrite(os.path.join(aug_person_path, f"{base_name}_aug{i}.jpg"), aug_img)

print("✅ Data augmentation completed!")
