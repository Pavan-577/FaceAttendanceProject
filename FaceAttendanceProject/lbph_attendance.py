import cv2
import os
import csv
from datetime import datetime
import numpy as np

DATASET_DIR = "training_images"
CSV_FILE = "attendance.csv"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_map = {}
label_id = 0

print("[INFO] Loading training images...")

for person in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        detected = face_cascade.detectMultiScale(img, 1.3, 5)

        for (x, y, w, h) in detected:
            faces.append(img[y:y+h, x:x+w])
            labels.append(label_id)

    label_id += 1

if len(faces) == 0:
    print("[ERROR] No training faces found")
    exit()

recognizer.train(faces, np.array(labels))
print("[INFO] Training completed")

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Name", "Date", "Time"])

def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")

    with open(CSV_FILE, "r") as f:
        for row in csv.DictReader(f):
            if row["Name"] == name and row["Date"] == today:
                return row["Time"]

    time_now = datetime.now().strftime("%H:%M:%S")
    with open(CSV_FILE, "a", newline="") as f:
        csv.writer(f).writerow([name, today, time_now])
    return time_now

cap = cv2.VideoCapture(0)
print("[INFO] Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces_detected:
        roi = gray[y:y+h, x:x+w]
        label, confidence = recognizer.predict(roi)

        if confidence < 70:
            name = label_map[label]
            time_in = mark_attendance(name)
            text = f"{name} | {time_in}"
        else:
            text = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Face Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
