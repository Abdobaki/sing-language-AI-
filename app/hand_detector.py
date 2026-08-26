import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions


# Hand skeleton connections for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17),                                 # Palm
]


class HandDetector:
    """Detects hand landmarks using MediaPipe Tasks API.

    Returns a list of 21 (x, y, z) tuples for each detected hand,
    and can draw the skeleton on a frame for visualization.
    """

    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )

    def __init__(self, model_dir=None, num_hands=1):
        # Determine model path
        if model_dir is None:
            model_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(model_dir, "hand_landmarker.task")

        # Auto-download the model if it doesn't exist
        if not os.path.exists(model_path):
            print("Downloading hand landmarker model...")
            urllib.request.urlretrieve(self.MODEL_URL, model_path)
            print("Model downloaded successfully!")

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_frame):
        """Detect hand landmarks in a BGR frame.

        Returns:
            list of 21 (x, y, z) tuples if a hand is found, else None.
            Coordinates are normalized [0, 1] relative to image size.
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)

        if not result.hand_landmarks:
            return None

        hands = []
        for hand in result.hand_landmarks:
            hands.append([(lm.x, lm.y, lm.z) for lm in hand])
        return hands

    def draw(self, frame, landmarks):
        """Draw landmarks and skeleton on the frame (in-place)."""
        h, w, _ = frame.shape
        coords = [(int(x * w), int(y * h)) for x, y, z in landmarks]

        # Draw skeleton lines
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, coords[start], coords[end], (0, 200, 255), 2)

        # Draw landmark dots
        for cx, cy in coords:
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    def close(self):
        """Release detector resources."""
        self._detector.close()
