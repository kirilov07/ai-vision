"""
DeepFace Real-time Emotion Detection — Webcam
Detects: emotion, age, gender per face
Press Q to quit.
"""

from deepface import DeepFace
import cv2

CAMERA_ID        = 0
ANALYZE_EVERY_N  = 5  # Run DeepFace every N frames (performance)

EMOTION_COLORS = {
    "happy":    (0, 255, 128),
    "sad":      (255, 100, 0),
    "angry":    (0, 0, 255),
    "surprise": (0, 200, 255),
    "fear":     (128, 0, 128),
    "disgust":  (0, 128, 0),
    "neutral":  (200, 200, 200),
}


def draw_face(frame, face: dict):
    region  = face["region"]
    emotion = face["dominant_emotion"]
    age     = face["age"]
    gender  = face["dominant_gender"]
    scores  = face["emotion"]

    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    color = EMOTION_COLORS.get(emotion, (255, 255, 255))

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = f"{emotion.upper()}  {gender}  ~{age}y"
    cv2.putText(frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # Confidence bar for dominant emotion
    conf = int(scores[emotion])
    bar_x = x
    bar_y = y + h + 6
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + w, bar_y + 8), (50, 50, 50), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(w * conf / 100), bar_y + 8), color, -1)
    cv2.putText(frame, f"{conf}%", (bar_x + w + 4, bar_y + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("DeepFace Emotion Detection running. Press Q to quit.")
    frame_count = 0
    last_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % ANALYZE_EVERY_N == 0:
            try:
                last_results = DeepFace.analyze(
                    frame,
                    actions=["emotion", "age", "gender"],
                    enforce_detection=False,
                    silent=True,
                )
            except Exception:
                last_results = []

        for face in last_results:
            draw_face(frame, face)

        cv2.imshow("DeepFace — Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
