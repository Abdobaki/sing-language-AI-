"""Data collection script.

Usage:
    python scripts/collect_data.py --label A

Show the ASL sign for the letter in front of the camera.
Press 's' to save the current frame's landmarks to data/landmarks.csv.
Press 'q' to quit.
"""

import argparse
import csv
import os
import sys

# Add project root to path so we can import app modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from app.camera import Camera
from app.hand_detector import HandDetector
from app.features import extract_features, feature_names


def main():
    parser = argparse.ArgumentParser(description="Collect hand landmark data for a sign.")
    parser.add_argument("--label", type=str, required=True, help="Sign letter to label (e.g. A)")
    args = parser.parse_args()

    label = args.label.strip().upper()
    if not label:
        parser.error("Enter a label.")
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    csv_path = os.path.join(data_dir, "landmarks.csv")
    os.makedirs(data_dir, exist_ok=True)

    # Check if CSV exists; if not, write header
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    if not write_header:
        with open(csv_path, newline="") as current:
            if next(csv.reader(current), []) != feature_names() + ["label"]:
                raise ValueError("Unexpected CSV header. Refusing to append.")
    csv_file = open(csv_path, "a", newline="")
    writer = csv.writer(csv_file)
    if write_header:
        writer.writerow(feature_names() + ["label"])

    # Initialize camera and detector
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cam = Camera()
    detector = HandDetector(model_dir=project_root)

    saved_count = 0
    print(f"Collecting data for letter: {label}")
    print("Press 's' to save a sample | Press 'q' to quit")

    try:
        while True:
            frame = cam.read_frame()
            if frame is None:
                break

            hands = detector.detect(frame)
            landmarks = hands[0] if hands else None

            if landmarks is not None:
                detector.draw(frame, landmarks)
                features = extract_features(landmarks)

                if features is not None:
                    # Show ready status
                    cv2.putText(frame, "HAND DETECTED - Press 's' to save",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Hand too small", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "No hand detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Display info
            cv2.putText(frame, f"Label: {label} | Saved: {saved_count}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.imshow(f"Collect Data - {label}", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s') and landmarks is not None:
                if features is not None:
                    row = features.tolist() + [label]
                    writer.writerow(row)
                    csv_file.flush()
                    saved_count += 1
                    print(f"  Saved sample #{saved_count} for {label}")

            elif key == ord('q'):
                break
    finally:
        csv_file.close()
        detector.close()
        cam.release()
        cv2.destroyAllWindows()
    print(f"\nDone! Total samples saved for {label}: {saved_count}")
    print(f"Dataset: {csv_path}")


if __name__ == "__main__":
    main()
