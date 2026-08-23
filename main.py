"""Real-time ASL Sign Language Recognition.

Usage:
    python main.py

Opens the webcam, detects hand landmarks, and predicts
the ASL letter being signed in real-time.

Press 'q' to quit.
"""

import os
import sys
import time
import cv2

from app.camera import Camera
from app.hand_detector import HandDetector
from app.features import extract_features
from app.predictor import Predictor


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))

    # Initialize modules
    cam = Camera()
    detector = HandDetector(model_dir=project_root)
    predictor = Predictor()

    prev_time = time.time()
    last_print_time = 0
    current_letter = ""
    current_confidence = 0.0
    min_confidence = 0.6  # Only display predictions above this threshold

    print("Sign Language AI is running. Press 'q' to exit.", flush=True)

    while True:
        frame = cam.read_frame()
        if frame is None:
            continue

        landmarks = detector.detect(frame)

        if landmarks:
            # Draw hand skeleton
            detector.draw(frame, landmarks)

            # Extract normalized features
            features = extract_features(landmarks)

            if features is not None:
                letter, confidence = predictor.predict(features)

                if confidence >= min_confidence:
                    current_letter = letter
                    current_confidence = confidence
                else:
                    current_letter = "?"
                    current_confidence = confidence

                # Print prediction accuracy/confidence immediately to terminal (unbuffered)
                now = time.time()
                if now - last_print_time > 0.3:
                    print(f"[AI Prediction] Sign: {current_letter} | Confidence: {current_confidence * 100:.1f}%", flush=True)
                    last_print_time = now
        else:
            current_letter = ""
            current_confidence = 0.0

        # --- Draw UI overlay ---

        # Large predicted letter
        if current_letter:
            # Background box for letter
            cv2.rectangle(frame, (10, 70), (160, 170), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 70), (160, 170), (0, 255, 0), 2)

            color = (0, 255, 0) if current_letter != "?" else (0, 165, 255)
            cv2.putText(frame, current_letter, (30, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, color, 4)

            # Confidence bar
            conf_text = f"{current_confidence * 100:.1f}%"
            cv2.putText(frame, conf_text, (170, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # Confidence bar visual
            bar_width = int(150 * current_confidence)
            bar_color = (0, 255, 0) if current_confidence >= min_confidence else (0, 165, 255)
            cv2.rectangle(frame, (170, 150), (170 + bar_width, 165), bar_color, -1)
            cv2.rectangle(frame, (170, 150), (320, 165), (100, 100, 100), 1)
        else:
            cv2.putText(frame, "Show your hand", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)

        # FPS counter
        current_time = time.time()
        fps = int(1 / (current_time - prev_time)) if (current_time - prev_time) > 0 else 0
        prev_time = current_time
        cv2.putText(frame, f"FPS: {fps}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Title
        cv2.putText(frame, "Sign Language AI", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Sign Language AI", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    detector.close()
    cam.release()
    cv2.destroyAllWindows()
    print("Goodbye!", flush=True)


if __name__ == "__main__":
    main()
