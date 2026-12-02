# Demo 3: Webcam Object Detection with YOLO (80 classes: person, phone, bottle, chair...)
# Install: pip install ultralytics opencv-python
# First run-il yolov8n.pt (~6 MB) auto download aakum -> internet venam
# Quit: press 'q'

import cv2
import time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # n = nano (fast, CPU-ilum ok)

cap = cv2.VideoCapture(0)
prev = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    results = model(frame, conf=0.5, verbose=False)   # confidence 50% mukalil mathram

    annotated = results[0].plot()   # boxes + labels auto draw

    # Detected objects count
    names = [model.names[int(c)] for c in results[0].boxes.cls]
    counts = {n: names.count(n) for n in set(names)}
    y = 60
    for name, cnt in counts.items():
        cv2.putText(annotated, f"{name}: {cnt}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y += 28

    # FPS
    now = time.time()
    fps = 1 / (now - prev)
    prev = now
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("YOLO Detection - press q to quit", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# Class activity:
#   - Phone, bottle, cup, book camera-de munnil kaanichu test cheyyuka
#   - Only person detect cheyyan: model(frame, classes=[0])
#   - conf=0.3 / 0.8 aakki result compare cheyyuka
