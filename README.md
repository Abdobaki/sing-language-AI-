# Sign Language AI

AI-powered real-time American Sign Language (ASL) recognition using computer vision and machine learning.

Uses **MediaPipe** for hand landmark detection and a **Random Forest** classifier trained on normalized hand pose features to recognize ASL alphabet letters from a webcam feed.

---

## Features

- Real-time hand tracking with 21-point skeleton visualization
- Normalized landmark features (position and scale invariant)
- ML-based sign classification with confidence scores
- Data collection tool to build your own dataset
- Modular architecture for easy extension

---

## Project Structure

```
sign-language-AI/
+-- app/
|   +-- camera.py          # Webcam capture
|   +-- hand_detector.py   # MediaPipe landmark detection
|   +-- features.py        # Normalization + feature extraction
|   +-- predictor.py       # Model loading + prediction
+-- scripts/
|   +-- collect_data.py    # Record landmarks to CSV
|   +-- train_model.py     # Train Random Forest model
+-- data/                  # Training data (git-ignored)
+-- models/                # Saved models (git-ignored)
+-- main.py                # Real-time inference app
+-- requirements.txt
```

---

## Setup

1. **Create virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Step 1: Collect Data
```bash
python scripts/collect_data.py --label A
```
Show the ASL sign for the letter. Press **s** to save samples, **q** to quit.
Repeat for each letter (A, B, C, D, L, etc.)

### Step 2: Train the Model
```bash
python scripts/train_model.py
```

### Step 3: Run Real-Time Recognition
```bash
python main.py
```

---

## Roadmap

- [x] Phase 1: Static ASL alphabet recognition (A-Z)
- [ ] Phase 2: Common word/phrase recognition
- [ ] Phase 3: Dynamic signs (temporal sequences with LSTM)
- [ ] Phase 4: Full sign language translation with speech output

---

## License

MIT License
