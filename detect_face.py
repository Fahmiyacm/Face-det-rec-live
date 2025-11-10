from mtcnn import MTCNN
import cv2
import os

detector = MTCNN()

def detect_faces(image_path, output_path=None):
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    faces = detector.detect_faces(image_rgb)

    for face in faces:
        x, y, width, height = face['box']
        cv2.rectangle(image, (x, y), (x+width, y+height), (0, 255, 0), 2)
        cv2.putText(image, "Face", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    if output_path:
        cv2.imwrite(output_path, image)

    return faces

# Test on an image
if __name__ == "__main__":
    faces = detect_faces("data_test/Al_Gore/Al_Gore_0002.jpg", "test_detected.jpg")
    print(f"Detected {len(faces)} face(s).")
