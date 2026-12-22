# NeuralSign-LSM

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=for-the-badge&logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Git](https://img.shields.io/badge/git-%23F05033.svg?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/github-%23121011.svg?style=for-the-badge&logo=github&logoColor=white)

A computer vision and deep learning engine built in Python. It tracks the 21 hand joints in real time to translate the Mexican Sign Language (LSM) alphabet into text and speech. The model was trained on a custom dataset of **41,753 samples** captured with a webcam (between 1,378 and 2,331 per letter), and the app offers a Free Mode for real-time translation and a Game Mode for practice.

It is a **desktop application**: it needs a webcam and runs on your computer, not in the browser. The on-screen interface and voice are in Spanish.

## ✨ Features

* **Deep learning model:** a dense neural network (TensorFlow/Keras) classifies the **A–Z alphabet** from the hand landmarks detected by MediaPipe, with **99.37% validation accuracy on recording sessions held out from training**.
* **Position and size independent:** landmarks are normalized against the wrist and the hand span, so a sign is recognized anywhere in the frame and at different distances from the camera.
* **Free Mode (real-time translation):** adaptive smoothing (dynamic EMA) and stability control: a sign is confirmed only when it is held for several consecutive frames above a confidence threshold.
* **Game Mode:** a spelling game with three difficulty levels plus a random one, streak multipliers, extra time per word, pause and a top-3 high score table.
* **Voice assistant:** offline text to speech (pyttsx3) on a separate thread, so speaking never stalls the video.
* **Modular architecture:** the AI engine is separated from the interface, and errors are written to a log file.

## 🔬 How it works

```
Camera frame ─► MediaPipe Hand Landmarker ─► 21 joints (x, y, z)
             ─► Normalization (wrist origin + hand scale)
             ─► Dense neural network ─► Letter + confidence
             ─► Stability control (several frames) ─► On-screen text + speech
```

1. **Tracking:** MediaPipe detects the hand and returns 21 points per frame, smoothed with an adaptive EMA filter to reduce jitter.
2. **Feature preparation:** the 63 coordinates are shifted so the wrist is the origin and divided by the hand span. The model therefore learns the *shape* of the sign, not its position or size on screen. Training and inference share the same function (`src/ai_engine/features.py`).
3. **Classification:** a dense network (256 → 128 → 64 neurons with batch normalization, Dropout and L2 regularization, and a 26-class softmax output) predicts the letter.
4. **Confirmation:** a letter is accepted only if it stays above **85% confidence for 5 consecutive frames** (`AI_CONFIDENCE_THRESHOLD` and `STABLE_FRAMES_REQUIRED` in `src/config/settings.py`); it is then shown and spoken.

## 📊 Model performance

The model is validated on the **last recording session of each letter**, held out from training.

| Metric | Value |
| --- | --- |
| Validation samples | 12,384 (held-out sessions) |
| Validation accuracy | **99.37%** |
| Macro F1 | 0.99 |
| Classes | 26 (A–Z) |

Most letters are close to 100%. Most errors happen between similar signs, mainly **J → I**, **K → N** and **V → K**. The per-letter report and the confusion matrix are in [`models/training_report_static.txt`](models/training_report_static.txt).

How to read these figures:

* The same validation samples are used to choose the epoch at which training stops, so the figure is somewhat optimistic.
* After validation, the shipped model is retrained on all the data for that number of epochs.
* The dataset does not record who made each capture, so the figure says nothing about how it performs with other people, cameras or lighting.

## ⚠️ Limitations

* Each letter is recognized as a **static pose**. For letters that involve movement in LSM (such as J or Z), the static model does not evaluate the trajectory.
* The letter **Ñ** is not included yet; words that contain it do not appear in the game.
* Only one hand is recognized at a time.

## 🛠 Tech stack

* **Language:** Python 3.12
* **Computer vision:** OpenCV, MediaPipe (Hand Landmarker)
* **Machine learning:** TensorFlow / Keras, scikit-learn, NumPy, Pandas
* **Accessibility and audio:** pyttsx3 (text to speech), pygame (sound effects, optional)

## 🚀 Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/jp-software-dev/neural-sign-lsm.git
   cd neural-sign-lsm
   ```
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
3. Activate it for your system:
   ```bash
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```
4. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the app (the trained model is included in `models/`):
   ```bash
   python src/main.py
   ```

Sound effects are optional and are loaded from `assets/sounds/` (`tick.wav`, `finish.wav`, `correct.wav`, `incorrect.wav`); without them the app runs silently.

## 🎮 Controls

| Key | Action |
| --- | --- |
| `1` | Free Mode (real-time translation) |
| `2` | Game Mode → choose a difficulty: `1` Easy, `2` Medium, `3` Hard, `4` Random, `5` Back |
| `3` | High scores (`B` to delete, `S` to confirm) |
| `P` | Pause or resume the game |
| `4` / `Esc` | Quit (from Free Mode or during a game) |
| `Esc` | Back to the menu (difficulty selection, countdown or pause) |
| `Enter` / `Esc` | Save or skip your name after a new high score |

To repeat a letter in Free Mode (for example, "LL"), lower your hand for a moment between the two signs. In Game Mode, double letters (such as the "RR" in *PERRO*) are accepted when you hold the sign again.

## 🧠 Train your own model

The dataset is **not included in the repository**: you have to capture your own first.

1. **Capture data** (from the project root):
   ```bash
   python -m src.ai_engine.data_gather
   ```
   Type a lowercase letter (`a`–`z`) to choose the sign, then use the **uppercase** actions: `C` saves one sample, `V` saves a burst of 500, `B` records a 30-frame movement sequence and `Q` (or `Esc`) quits. Samples are appended to `data/processed/landmarks.csv`. If there are reference images in `data/reference_images/` (`A.png`, `B.png`, …), they are shown on screen.

2. **Train:**
   ```bash
   python -m src.ai_engine.trainer --mode static
   ```
   The trainer validates on the **last recording session of each letter**, writes the report to `models/training_report_static.txt` and then retrains on all the data for the best number of epochs. With `--no-final-fit` the validated model is saved without retraining.

There is an experimental sequence model with `--mode lstm`. It is saved separately as `models/lsm_model_lstm.h5` and enabled with `USE_LSTM_MODEL = True` in `src/config/settings.py`.

## 📂 Project structure

```
NeuralSign-LSM/
├── hand_landmarker.task      # MediaPipe hand landmark model
├── requirements.txt          # Dependencies
├── models/                   # Trained model, labels, scaler and report
├── data/processed/           # landmarks.csv (training data, not versioned)
└── src/
    ├── main.py               # Main loop, state machine and interface
    ├── config/settings.py    # Paths and hyperparameters
    ├── ai_engine/
    │   ├── hand_tracking.py  # MediaPipe tracking and adaptive smoothing
    │   ├── features.py       # Normalization shared by training and inference
    │   ├── data_gather.py    # Data capture tool
    │   └── trainer.py        # Training, validation and reports
    ├── modules/              # Game logic, words, voice, sounds and scores
    └── utils/logger.py       # Error logging (logs/app_errors.log)
```

## 🗺 Roadmap

* Recognition of whole words and phrases.
* Recognition of letters with movement (J, K, Ñ, Q, X, Z) with the LSTM model.
* Adding the letter Ñ.

## 👤 Author

Juan Pablo Mercado Arizmendi
