import cv2


class Camera:
    """Webcam capture wrapper. Opens camera, reads and flips frames."""

    def __init__(self, device=0, width=640, height=480):
        self.cap = cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

    def read_frame(self):
        """Return a horizontally-flipped BGR frame, or None on failure."""
        success, frame = self.cap.read()
        if not success:
            return None
        return cv2.flip(frame, 1)

    def release(self):
        """Release camera resources."""
        self.cap.release()
