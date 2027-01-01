# Real-time ASL Sign Language Recognition.

# Usage:
#     python main.py

# Opens the webcam, detects hand landmarks, and predicts
# the ASL letter being signed in real-time.

# Press 'q' to quit.

import os
import sys
import time
import cv2

from app.camera import Camera
from app.hand_detector import HandDetector
from app.features import extract_features
from app.predictor import Predictor
from app.buffer import SpellerBuffer
from app.speaker import Speaker

def detect_crossed_hands(hands_list):
    """Detect if two hands are crossed in an X shape."""
    if len(hands_list) < 2:
        return False

    hand1 = hands_list[0]
    hand2 = hands_list[1]

    # Hand is a list of (x,y,z) tuples
    wrist1_x = hand1[0][0]
    wrist2_x = hand2[0][0]

    # Are wrists very close to each other horizontally?
    if abs(wrist1_x - wrist2_x) < 0.15:
        index_tip1_x = hand1[8][0]
        index_tip2_x = hand2[8][0]

        if abs(index_tip1_x - index_tip2_x) > 0.2:
            return True

    return False

def main():
    project_root = os.path.dirname(os.path.abspath(__file__))

    # Initialize modules
    predictor = Predictor()
    detector = HandDetector(model_dir=project_root, num_hands=2)
    cam = Camera()
    buffer = SpellerBuffer(debounce_time=0.8, space_time=2.0)
    speaker = Speaker()

    prev_time = time.time()
    last_print_time = 0
    current_letter = ""
    current_confidence = 0.0
    min_confidence = 0.65  # Increased slightly for better stability

    print("Sign Language AI is running. Press 'q' to exit.")

    try:
        while True:
            frame = cam.read_frame()
            if frame is None:
                print("Camera read failed.")
                break

            hands = detector.detect(frame)
            is_hand_visible = False
            are_hands_crossed = False

            if hands:
                is_hand_visible = True

                # Check for crossed hands (delete gesture)
                if len(hands) >= 2:
                    are_hands_crossed = detect_crossed_hands(hands)

                # Process main signing hand (usually index 0)
                main_hand = hands[0]
                detector.draw(frame, main_hand)

                # Extract normalized features
                features = extract_features(main_hand)

                if features is not None and not are_hands_crossed:
                    letter, confidence = predictor.predict(features)

                    if confidence >= min_confidence:
                        current_letter = letter
                        current_confidence = confidence
                    else:
                        current_letter = "?"
                        current_confidence = confidence
                elif are_hands_crossed:
                    current_letter = "DELETE"
                    current_confidence = 1.0
                else:
                    current_letter = "?"
                    current_confidence = 0.0
            else:
                current_letter = ""
                current_confidence = 0.0

            # Feed the buffer
            was_spaced = buffer.space_added
            full_text = buffer.process(current_letter if current_letter != "DELETE" and current_letter != "?" else "",
                                       is_hand_visible,
                                       are_hands_crossed)

            # Speak newly completed words
            if buffer.space_added and not was_spaced and buffer.current_sentence.strip():
                words = buffer.current_sentence.strip().split(" ")
                if words:
                    last_word = words[-1]
                    speaker.speak(last_word)

            # Print prediction confidence to terminal
            now = time.time()
            if now - last_print_time > 0.4 and current_letter:
                print(f"Detected: {current_letter} | Confidence: {current_confidence * 100:.1f}% | Text: {full_text}")
                last_print_time = now

            # --- Draw UI overlay ---

            # Large predicted letter
            if current_letter:
                # Background box for letter
                cv2.rectangle(frame, (10, 70), (160, 170), (0, 0, 0), -1)
                cv2.rectangle(frame, (10, 70), (160, 170), (0, 255, 0) if current_letter != "DELETE" else (0, 0, 255), 2)

                color = (0, 255, 0) if current_letter != "?" else (0, 165, 255)
                if current_letter == "DELETE": color = (0, 0, 255)

                display_text = current_letter
                if current_letter == "DELETE": display_text = "DEL"

                cv2.putText(frame, display_text, (30, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.5 if current_letter != "DELETE" else 1.5, color, 4)

                # Confidence bar
                conf_text = f"{current_confidence * 100:.0f}%"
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

            # Draw constructed sentence at bottom
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
            cv2.putText(frame, f"Text: {full_text}", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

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
    finally:
        speaker.close()
        detector.close()
        cam.release()
        cv2.destroyAllWindows()
    print("Goodbye!")


if __name__ == "__main__":
    main()
