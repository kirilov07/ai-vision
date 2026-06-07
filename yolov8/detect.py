"""
YOLOv8 Real-time Object Detection — Webcam
Model: yolov8n.pt (COCO 80 classes, downloads automatically)
Press Q to quit.
"""

from ultralytics import YOLO
import cv2

MODEL_PATH  = "yolov8n.pt"
CONFIDENCE  = 0.5
CAMERA_ID   = 0


def main():
    model = YOLO(MODEL_PATH)
    cap   = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("YOLOv8 running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        results = model(frame, stream=True, conf=CONFIDENCE, verbose=False)

        for result in results:
            annotated = result.plot()
            cv2.imshow("YOLOv8 — Object Detection", annotated)

            # Print detections to console
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label  = model.names[cls_id]
                conf   = float(box.conf[0])
                print(f"  {label}: {conf:.2f}")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
