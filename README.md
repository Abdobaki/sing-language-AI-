# Control Mouse by Camera (Virtual Mouse) 🖱️📷

An AI-powered computer vision application that allows you to control your system's mouse cursor and perform clicks in real-time using hand gestures captured via your webcam.

Built with **OpenCV**, **MediaPipe (Hand Landmarker Tasks API)**, and **PyAutoGUI**.

---

## ✨ Features

- **Real-Time Hand Tracking**: Uses Google's MediaPipe Hand Landmarker model for fast, robust hand skeleton and landmark tracking.
- **Smooth Cursor Movement**: Implements exponential smoothing algorithms to reduce jitter and ensure fluid cursor motion.
- **Pinch-to-Click**: Intuitive gesture detection (pinching thumb and index fingertips together) triggers mouse clicks with debouncing / cooldown to prevent accidental double-clicks.
- **Visual Feedback**: On-screen real-time FPS counter and visual highlight indicator whenever a click is triggered.
- **Auto-Model Setup**: Automatically downloads the required MediaPipe model (`hand_landmarker.task`) on first run if not already present.

---

## 🛠️ Requirements

- Python 3.8+
- Webcam

### Dependencies

- `opencv-python`
- `mediapipe`
- `pyautogui`

---

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Abdobaki/Control-mouse-by-camera-.git
   cd Control-mouse-by-camera-
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🎮 How to Run

Run the main script:
```bash
python virtual_mouse.py
```

### Controls & Gestures:
- **Move Cursor**: Move your hand in front of the camera; your index finger tip controls cursor position.
- **Left Click**: Pinch your index finger and thumb together.
- **Exit**: Focus on the webcam preview window and press `q`.

---

## 📄 License

This project is licensed under the MIT License.
