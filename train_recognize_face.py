import os
import face_recognition
import pickle
import cv2

# Paths
TRAIN_DIR = "data_train_augmented"
MODEL_PATH = "models/face_encodings.pkl"

# Step 1: Encode all faces in training set
def encode_faces():
    known_encodings = []
    known_names = []

    for person in os.listdir(TRAIN_DIR):
        person_path = os.path.join(TRAIN_DIR, person)
        if not os.path.isdir(person_path):
            continue

        for img_file in os.listdir(person_path):
            img_path = os.path.join(person_path, img_file)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)

            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(person)

    # Save encodings
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)

    print("✅ Training complete. Encodings saved.")

# Step 2: Recognize faces in test images
def recognize_faces(image_path):
    # Load known encodings
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)

    image = cv2.imread(image_path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Detect and encode faces
    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(data["encodings"], face_encoding)
        name = "Unknown"

        if True in matches:
            match_index = matches.index(True)
            name = data["names"][match_index]

        # Draw box + name
        cv2.rectangle(image, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(image, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # Save or display
    cv2.imwrite("recognized_result.jpg", image)
    print(f"✅ Recognition done. Saved as recognized_result.jpg")

if __name__ == "__main__":
    encode_faces()
    recognize_faces("data_test/Bill_Frist/Bill_Frist_0002.jpg")
