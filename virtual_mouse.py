import os
import time
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import pyautogui

# 1. Optimize PyAutoGUI performance (removes default 100ms artificial delay)
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

# 2. Download model file if not exists
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded successfully!")

# 3. Hand connections for skeleton visualization
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm
]

# 4. Initialize detector (1 hand for maximum speed and lower CPU load)
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# 5. Setup camera & screen
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

screen_width, screen_height = pyautogui.size()

# Smoothing and debounce state
SMOOTHING = 0.35  # Smoothing factor (higher = faster, lower = smoother)
prev_x, prev_y = screen_width // 2, screen_height // 2
last_click_time = 0
CLICK_COOLDOWN = 0.35  # Minimum seconds between clicks
click_display_until = 0

# FPS calculation
prev_frame_time = 0

print("Optimized Virtual Mouse is running. Press 'q' in the window to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    # Flip horizontally for natural mirror interaction
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Detect landmarks
    result = detector.detect(mp_image)
    current_time = time.time()

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            # Landmark coordinates
            coords = []
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                coords.append((cx, cy))
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

            # Draw skeleton lines
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, coords[start_idx], coords[end_idx], (0, 200, 255), 2)

            # Fingertips (8: Index, 4: Thumb)
            index_tip = hand_landmarks[8]
            thumb_tip = hand_landmarks[4]

            # Map index fingertip to screen coordinates
            target_x = int(index_tip.x * screen_width)
            target_y = int(index_tip.y * screen_height)

            # Exponential smoothing to eliminate cursor jitter
            curr_x = int(prev_x + (target_x - prev_x) * SMOOTHING)
            curr_y = int(prev_y + (target_y - prev_y) * SMOOTHING)
            prev_x, prev_y = curr_x, curr_y

            # Move mouse pointer instantly (zero lag)
            pyautogui.moveTo(curr_x, curr_y)

            # Non-blocking pinch detection (Thumb + Index)
            dx = abs(index_tip.x - thumb_tip.x)
            dy = abs(index_tip.y - thumb_tip.y)
            if dx < 0.045 and dy < 0.045:
                if current_time - last_click_time > CLICK_COOLDOWN:
                    pyautogui.click()
                    last_click_time = current_time
                    click_display_until = current_time + 0.25

    # Visual click feedback (non-blocking)
    if current_time < click_display_until and result.hand_landmarks:
        index_coord = (int(result.hand_landmarks[0][8].x * w), int(result.hand_landmarks[0][8].y * h))
        cv2.circle(frame, index_coord, 12, (0, 0, 255), -1)
        cv2.putText(frame, "CLICK!", (index_coord[0] + 15, index_coord[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Calculate and display FPS
    fps = int(1 / (current_time - prev_frame_time)) if (current_time - prev_frame_time) > 0 else 0
    prev_frame_time = current_time
    cv2.putText(frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Optimized Virtual Mouse", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
