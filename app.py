import streamlit as st
import cv2
import face_recognition
import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# -----------------------------
# Load trained encodings
MODEL_PATH = "models/face_encodings.pkl"
with open(MODEL_PATH, "rb") as f:
    data = pickle.load(f)

st.title("🟢 Face Recognition with Precision & Recall")
st.sidebar.title("Options")

# -----------------------------
# Options: Upload or Webcam
option = st.sidebar.selectbox("Select Input", ["Upload Image", "Webcam"])

# Metrics lists
precisions, recalls, confidences = [], [], []

# -----------------------------
def calculate_metrics(recognized_names, known_names):
    if not recognized_names:
        return 0, 0, 0

    tp = sum([1 for name, _ in recognized_names if name in known_names])
    fp = sum([1 for name, _ in recognized_names if name not in known_names])
    fn = len(known_names) - tp if len(known_names) > tp else 0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    confidence = np.mean([conf for _, conf in recognized_names]) if recognized_names else 0
    return precision, recall, confidence

# -----------------------------
def recognize_faces(image_array):
    rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    recognized_names = []

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(data["encodings"], face_encoding)
        name = "Unknown"
        confidence = 0.0

        distances = face_recognition.face_distance(data["encodings"], face_encoding)
        if len(distances) > 0:
            best_match_index = np.argmin(distances)
            confidence = 1 - distances[best_match_index]
            if matches[best_match_index]:
                name = data["names"][best_match_index]

        recognized_names.append((name, confidence))

        cv2.rectangle(image_array, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(image_array, f"{name} ({confidence:.2f})", (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return image_array, recognized_names

# -----------------------------
def plot_metrics():
    st.subheader("📈 Precision, Recall & Confidence Over Time")
    fig, ax = plt.subplots()
    ax.plot(precisions, label='Precision', marker='o')
    ax.plot(recalls, label='Recall', marker='x')
    ax.plot(confidences, label='Confidence', marker='s')
    ax.set_xlabel("Frame/Image Index")
    ax.set_ylabel("Score (0–1)")
    ax.legend()
    ax.set_ylim(0, 1)
    st.pyplot(fig)

# -----------------------------
# Upload Image Option
if option == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_array = np.array(image.convert("RGB"))
        result_img, recognized_names = recognize_faces(image_array)

        st.image(result_img, channels="RGB")
        st.write("Recognized faces:", recognized_names)

        known_names = list(set(data["names"]))  # assume all names are valid known ones
        p, r, c = calculate_metrics(recognized_names, known_names)
        precisions.append(p)
        recalls.append(r)
        confidences.append(c)
        plot_metrics()

# -----------------------------
# Webcam Option
elif option == "Webcam":
    stframe = st.image([])
    run = st.checkbox("Run Webcam")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not access webcam")
    else:
        while run:
            ret, frame = cap.read()
            if not ret:
                break

            frame, recognized_names = recognize_faces(frame)
            stframe.image(frame, channels="BGR")

            known_names = list(set(data["names"]))
            p, r, c = calculate_metrics(recognized_names, known_names)
            precisions.append(p)
            recalls.append(r)
            confidences.append(c)
            plot_metrics()

        cap.release()
