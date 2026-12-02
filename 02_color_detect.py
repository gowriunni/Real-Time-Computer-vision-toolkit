# Demo 2: Webcam Color Object Detection (HSV + Contours)
# Oru red/blue/green object camera-de munnil kaanikkuka
# Trackbars use cheythu colour range live aayi maattam
# Quit: press 'q'

import cv2
import numpy as np

def nothing(x):
    pass

cv2.namedWindow("Controls")
# Default values = BLUE colour
cv2.createTrackbar("H Min", "Controls", 100, 179, nothing)
cv2.createTrackbar("H Max", "Controls", 130, 179, nothing)
cv2.createTrackbar("S Min", "Controls", 100, 255, nothing)
cv2.createTrackbar("S Max", "Controls", 255, 255, nothing)
cv2.createTrackbar("V Min", "Controls", 50, 255, nothing)
cv2.createTrackbar("V Max", "Controls", 255, 255, nothing)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)   # BGR -> HSV (colour detect-inu easy)

    h1 = cv2.getTrackbarPos("H Min", "Controls")
    h2 = cv2.getTrackbarPos("H Max", "Controls")
    s1 = cv2.getTrackbarPos("S Min", "Controls")
    s2 = cv2.getTrackbarPos("S Max", "Controls")
    v1 = cv2.getTrackbarPos("V Min", "Controls")
    v2 = cv2.getTrackbarPos("V Max", "Controls")

    mask = cv2.inRange(hsv, np.array([h1, s1, v1]), np.array([h2, s2, v2]))

    # Noise remove cheyyan (morphology)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 1000:   # cheriya dots ignore
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"Object ({cx},{cy})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    result = cv2.bitwise_and(frame, frame, mask=mask)

    cv2.imshow("Webcam", frame)
    cv2.imshow("Mask", mask)
    cv2.imshow("Result", result)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# HSV quick reference (H range in OpenCV = 0-179):
#   Red   : 0-10  and 170-179
#   Green : 40-80
#   Blue  : 100-130
#   Yellow: 20-35
