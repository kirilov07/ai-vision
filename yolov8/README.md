# YOLOv8 — Real-time Object Detection

You Only Look Once v8 by Ultralytics. Detects and classifies 80 object classes from the COCO dataset in a single forward pass — fast enough for real-time webcam inference on CPU, and CUDA-accelerated on Jetson.

---

## Demo

<!-- Add a screenshot or screen recording here -->
> 📷 _Add a screenshot of detections or a screen recording to `assets/` and link it here_

---

## How it works

YOLOv8 divides the image into a grid and predicts bounding boxes + class probabilities simultaneously. Unlike two-stage detectors, there's no separate region proposal step — detection and classification happen in one pass.

**Model sizes:**

| Model | Speed | Accuracy | Use case |
|-------|-------|----------|----------|
| YOLOv8n (nano) | Fastest | Lowest | Edge devices (Jetson) |
| YOLOv8s (small) | Fast | Good | CPU inference |
| YOLOv8m (medium) | Moderate | Better | GPU inference |
| YOLOv8l / x | Slower | Best | Server inference |

---

## Code — Webcam inference

```python
from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")  # Downloads automatically on first run

cap = cv2.VideoCapture(0)   # 0 = default webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True, conf=0.5)

    for result in results:
        annotated = result.plot()  # Draw boxes + labels on frame
        cv2.imshow("YOLOv8 Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## How to run

```bash
pip install ultralytics opencv-python
python detect.py
```

Press `Q` to quit. The model file (`yolov8n.pt`) downloads automatically (~6 MB) on first run.

---

## Output

Each detection shows:
- **Bounding box** around the detected object
- **Class label** (person, car, dog, bottle…)
- **Confidence score** (0.0–1.0)

---

## Connection to S.Y.N.A.P.S.E

In S.Y.N.A.P.S.E, YOLOv8n is loaded with a **601-class custom model** instead of the standard 80-class COCO weights. In **Object mode**, detected class → scent mapping → relay command to Arduino.
