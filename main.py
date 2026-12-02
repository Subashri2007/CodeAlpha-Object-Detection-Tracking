import cv2
from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Open sample video
cap = cv2.VideoCapture("solutions_ci_demo.mp4")

if not cap.isOpened():
    print("Error: Cannot open video file!")
    exit()

print("Object Detection and Tracking Started!")
print("Press Q to stop.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Video completed!")
        break

    # Detect and track objects
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.3
    )

    # Draw bounding boxes and tracking IDs
    annotated_frame = results[0].plot()

    # Display output
    cv2.imshow(
        "AI Object Detection and Tracking",
        annotated_frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Object Detection Stopped!")