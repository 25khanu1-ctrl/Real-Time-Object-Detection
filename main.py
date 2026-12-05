
import cv2
from ultralytics import YOLO
import time

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

print("Advanced Object Detector Started!")
print("Press Q to stop.")

prev_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects
    results = model(frame, conf=0.40)

    # Draw detection boxes
    output = results[0].plot()

    # Count objects
    object_count = len(results[0].boxes)

    cv2.putText(
        output,
        f"Total Objects: {object_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display object confidence
    for box in results[0].boxes:
        confidence = float(box.conf[0]) * 100
        class_id = int(box.cls[0])
        name = model.names[class_id]

        print(f"{name}: {confidence:.1f}%")

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display output
    cv2.imshow("Advanced AI Object Detector", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Detector stopped!")
