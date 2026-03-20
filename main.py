from ultralytics import YOLO
import cv2
import numpy as np
from matplotlib.path import Path
import time

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Choose mode: "webcam" or "video"
MODE = "webcam"
VIDEO_PATH = "input.mp4"

if MODE == "webcam":
    cap = cv2.VideoCapture(0)
else:
    cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Cannot access video source")
    exit()

# Define zones
danger_zone = np.array([(100,100), (500,100), (500,300), (100,300)])
safe_zone = np.array([(100,300), (500,300), (500,500), (100,500)])

danger_path = Path(danger_zone)
safe_path = Path(safe_zone)

DANGER_THRESHOLD = 2

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    results = model(frame)[0]

    danger_count = 0
    safe_count = 0

    for box in results.boxes:
        cls = int(box.cls[0])

        if cls == 0:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if danger_path.contains_point((cx, cy)):
                color = (0, 0, 255)
                danger_count += 1
            elif safe_path.contains_point((cx, cy)):
                color = (0, 255, 0)
                safe_count += 1
            else:
                color = (255, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 5, color, -1)

    cv2.polylines(frame, [danger_zone], True, (0, 0, 255), 2)
    cv2.polylines(frame, [safe_zone], True, (0, 255, 0), 2)

    cv2.putText(frame, f"Danger: {danger_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(frame, f"Safe: {safe_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if danger_count > DANGER_THRESHOLD:
        cv2.putText(frame, "ALERT: OVERCROWDED!", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.putText(frame, f"FPS: {int(fps)}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Crowd Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()