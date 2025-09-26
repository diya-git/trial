import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model (you can use yolov8n.pt, yolov8s.pt, or your custom weights)
model = YOLO("yolov8n.pt")

# Open input video
cap = cv2.VideoCapture("input_video.mp4")

# Output video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output_video.mp4", fourcc, int(cap.get(5)), 
                      (int(cap.get(3)), int(cap.get(4))))

# Allowed vehicle classes (YOLO class IDs for COCO dataset)
vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Tracking dictionary
track_history = {}
vehicle_count_forward = 0
vehicle_count_backward = 0

# Mid line reference (horizontal center)
frame_height = int(cap.get(4))
#mid_line = frame_height // 2

line1_y = frame_height // 3
line2_y = 2 * frame_height // 3


# Unique ID counter
vehicle_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)

    detections = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls in vehicle_classes:  # Only vehicles
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                if conf > 0.4:  # Confidence threshold
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    detections.append((cx, cy, x1, y1, x2, y2))

    # Match detections to existing tracked objects
    new_track_history = {}
    for (cx, cy, x1, y1, x2, y2) in detections:
        assigned = False
        for vid, history in track_history.items():
            prev_cx, prev_cy = history[-1]
            dist = np.hypot(cx - prev_cx, cy - prev_cy)
            if dist < 50:  # Distance threshold for matching
                new_track_history[vid] = history + [(cx, cy)]
                assigned = True
# Determine direction using two lines
if len(history) > 5:
    prev_cy = history[-2][1]
    # Moving downward across line1
    if prev_cy < line1_y <= cy:
        vehicle_count_forward += 1
    # Moving upward across line2
    elif prev_cy > line2_y >= cy:
        vehicle_count_backward += 1


        if not assigned:
            vehicle_id += 1
            new_track_history[vehicle_id] = [(cx, cy)]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    track_history = new_track_history

    # Draw mid line
    # Draw two lines
    cv2.line(frame, (0, line1_y), (frame.shape[1], line1_y), (0, 255, 0), 2)  # green
    cv2.line(frame, (0, line2_y), (frame.shape[1], line2_y), (0, 0, 255), 2)  # red


    # Display counts
    cv2.putText(frame, f"Forward: {vehicle_count_forward}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Backward: {vehicle_count_backward}", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    out.write(frame)
    cv2.imshow("Vehicle Detection & Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
#Last 3 lines are there below this line
cap.release()
out.release()
cv2.destroyAllWindows()

