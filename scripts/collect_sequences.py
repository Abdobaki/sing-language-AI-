import os
import cv2
import numpy as np
import argparse

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.camera import Camera
from app.hand_detector import HandDetector
from app.features import extract_features

# Configuration
SEQUENCE_LENGTH = 30  # Fixed number of frames per sign

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--word", required=True, help="The word to record (e.g., Hello)")
    args = parser.parse_args()

    if not args.word.replace(" ", "").isalpha():
        parser.error("Use letters and spaces for the word.")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data", "sequences", args.word)
    os.makedirs(data_dir, exist_ok=True)

    # Count existing files to avoid overwriting
    existing_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
    sequence_count = max((int(f[:-4]) for f in existing_files if f[:-4].isdigit()), default=-1) + 1

    recorded = 0
    cam = Camera()
    detector = HandDetector(model_dir=project_root)

    print(f"\nRecording sequences for word: '{args.word}'")
    print(f"Already have {len(existing_files)} recordings.")
    print("--------------------------------------------------")
    print("Instructions:")
    print("1. Get your hand(s) ready in frame.")
    print(f"2. Press 's' to start recording a {SEQUENCE_LENGTH}-frame sequence.")
    print("3. Perform the moving sign fluidly.")
    print("4. Press 'q' to quit.")
    print("--------------------------------------------------\n")

    is_recording = False
    sequence_data = []

    try:
        while True:
            frame = cam.read_frame()
            if frame is None:
                break

            display_frame = frame.copy()

            hands = detector.detect(frame)
            if hands:
                main_hand = hands[0]
                detector.draw(display_frame, main_hand)
                features = extract_features(main_hand)

                if is_recording:
                    sequence_data.append(features if features is not None else np.zeros(63))
            elif is_recording:
                # If hand is lost during recording, record a blank frame (zeros) to keep length consistent
                sequence_data.append(np.zeros(63))

            # UI Overlay
            if is_recording:
                frames_left = SEQUENCE_LENGTH - len(sequence_data)
                cv2.putText(display_frame, f"RECORDING! Frames left: {frames_left}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                # Stop recording when we hit SEQUENCE_LENGTH
                if len(sequence_data) == SEQUENCE_LENGTH:
                    is_recording = False

                    # Save sequence
                    filepath = os.path.join(data_dir, f"{sequence_count}.npy")
                    np.save(filepath, np.array(sequence_data))
                    print(f"Saved {filepath}")
                    sequence_count += 1
                    recorded += 1
                    sequence_data = []
            else:
                cv2.putText(display_frame, f"Word: {args.word} | Count: {sequence_count}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, "Press 's' to Record", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            cv2.imshow("Record Sequence", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and not is_recording:
                is_recording = True
                sequence_data = []
                print(f"Starting recording {sequence_count}...")
                # Slight delay to get ready
                cv2.waitKey(500)
    finally:
        detector.close()
        cam.release()
        cv2.destroyAllWindows()
    print(f"\nFinished! Recorded {recorded} new sequences for '{args.word}'.")

if __name__ == "__main__":
    main()
