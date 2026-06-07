"""
OpenCV Color Filter — HSV Masking
Isolates a specific color from the webcam feed in real time.
Adjust LOWER/UPPER HSV values to target a different color.
Press Q to quit.
"""

import cv2
import numpy as np

CAMERA_ID = 0

# HSV range for blue — adjust to your target color
# Use the trackbar version below for easy tuning
LOWER_HSV = np.array([100, 120,  70])
UPPER_HSV = np.array([130, 255, 255])


def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Color filter running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR (OpenCV default) to HSV
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Create binary mask: white where color matches, black elsewhere
        mask = cv2.inRange(hsv, LOWER_HSV, UPPER_HSV)

        # Clean up mask with morphological ops
        kernel = np.ones((5, 5), np.uint8)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Apply mask to original frame
        result = cv2.bitwise_and(frame, frame, mask=mask)

        cv2.imshow("Original", frame)
        cv2.imshow("Mask",     mask)
        cv2.imshow("Filtered", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
