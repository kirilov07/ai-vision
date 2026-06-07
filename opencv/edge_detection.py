"""
OpenCV Canny Edge Detection — Live Webcam
Detects edges in real time using the Canny algorithm.
Press Q to quit, +/- to adjust threshold.
"""

import cv2

CAMERA_ID   = 0
THRESHOLD_1 = 50
THRESHOLD_2 = 150


def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    t1, t2 = THRESHOLD_1, THRESHOLD_2
    print(f"Edge detection running. Thresholds: {t1}/{t2}")
    print("Press '+'/'-' to increase/decrease thresholds. Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, t1, t2)

        # Side-by-side comparison
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        combined  = cv2.hconcat([frame, edges_bgr])
        cv2.putText(combined, f"Thresholds: {t1} / {t2}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Original | Canny Edges", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("+") or key == ord("="):
            t1 = min(t1 + 10, 255); t2 = min(t2 + 10, 255)
        elif key == ord("-"):
            t1 = max(t1 - 10, 0);   t2 = max(t2 - 10, 0)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
