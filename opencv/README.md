# OpenCV — Image Processing Fundamentals

Core image processing operations with OpenCV: color space manipulation, filters, edge detection, contour finding, and morphological operations. These are the building blocks behind every computer vision pipeline.

---

## Demo

<!-- Add screenshots here -->
> 📷 _Add before/after screenshots to `assets/` and link them here_

---

## Scripts in this folder

| Script | What it demonstrates |
|--------|---------------------|
| `color_filter.py` | HSV color masking — isolate a color from webcam feed |
| `edge_detection.py` | Canny edge detection on live video |
| `contours.py` | Find and draw contours around detected shapes |

---

## Code — Color Filter (HSV Masking)

```python
import cv2
import numpy as np

cap = cv2.VideoCapture(0)

# HSV range for blue color
LOWER = np.array([100, 120, 70])
UPPER = np.array([130, 255, 255])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    result = cv2.bitwise_and(frame, frame, mask=mask)

    cv2.imshow("Original", frame)
    cv2.imshow("Mask",     mask)
    cv2.imshow("Filtered", result)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## How to run

```bash
pip install opencv-python numpy
python color_filter.py    # Color masking
python edge_detection.py  # Canny edges
python contours.py        # Shape contours
```

---

## Why this matters

OpenCV is the preprocessing layer in every CV pipeline. Before YOLOv8 or DeepFace sees a frame, OpenCV handles capture, resize, color conversion, and normalization. Understanding these primitives is what separates engineers who use AI models from engineers who build the systems around them.
