# DeepFace — Emotion Recognition & Face Analysis

DeepFace is a Python framework wrapping state-of-the-art face recognition models (VGG-Face, FaceNet, ArcFace) and facial attribute analysis. This demo focuses on **real-time emotion detection** from a webcam feed — the same pipeline used in S.Y.N.A.P.S.E's Emotion mode.

---

## Demo

<!-- Add a screenshot or screen recording here -->
> 📷 _Add a screenshot showing detected faces and emotion labels to `assets/`_

---

## Detected attributes

| Attribute | Values |
|-----------|--------|
| Emotion | angry, disgust, fear, happy, sad, surprise, neutral |
| Age | estimated age (integer) |
| Gender | Man / Woman |
| Race | asian, black, indian, latino hispanic, middle eastern, white |

---

## How it works

1. OpenCV captures a frame from the webcam.
2. DeepFace detects all faces in the frame.
3. For each face, it runs attribute analysis (emotion, age, gender).
4. Results are drawn on the frame and displayed.

The emotion classifier uses a CNN trained on FER-2013. Dominant emotion is the class with highest softmax probability.

---

## Code

```python
from deepface import DeepFace
import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        results = DeepFace.analyze(
            frame,
            actions=["emotion", "age", "gender"],
            enforce_detection=False
        )
        for face in results:
            region  = face["region"]
            emotion = face["dominant_emotion"]
            age     = face["age"]
            gender  = face["dominant_gender"]

            x, y, w, h = region["x"], region["y"], region["w"], region["h"]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            label = f"{emotion} | {gender} ~{age}"
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    except Exception:
        pass  # No face detected in frame

    cv2.imshow("DeepFace — Emotion Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## How to run

```bash
pip install deepface opencv-python
python emotion.py
```

Press `Q` to quit. DeepFace downloads model weights automatically on first run (~500 MB total for all models).

---

## Connection to S.Y.N.A.P.S.E

In S.Y.N.A.P.S.E's **Emotion mode**, the dominant emotion drives the scent selection:
- `happy` → citrus/energizing scent
- `sad` → lavender/calming scent
- `neutral` → ambient/light scent
- etc.
