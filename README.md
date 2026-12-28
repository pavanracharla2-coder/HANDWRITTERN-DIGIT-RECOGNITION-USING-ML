# Digit Recognizer

Draw a number (0–9) on your screen, and the app guesses what it is right away.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17-FF6F00?logo=tensorflow&logoColor=white)

## Features

- Draw digits with your mouse, finger, or stylus.
- See predictions update automatically as you draw.
- Upload an image or drag and drop one onto the canvas.
- View a confidence chart for all digits (0–9).
- Undo, clear (`C`), or predict (`Enter`) quickly.
- Switch between light and dark mode.

## Tech Stack

- **Python & Flask** – Runs the web server and API.
- **TensorFlow / Keras** – Trains the AI model (CNN).
- **HTML, CSS & JavaScript** – Builds the drawing canvas and UI.
- **Chart.js** – Displays the probability bar chart.

## Project Structure

```text
digit-recognizer/
├── app.py                # Starts the web app
├── train_model.py        # Trains the AI model
├── utils.py              # Cleans up your drawing for the model
├── model/digit_cnn.keras # Saved AI model
├── requirements.txt      # Python packages needed
├── templates/index.html  # Web page
└── static/               # Styles and JavaScript
```

## How to Run It

1. Download the project:
   ```bash
   git clone https://github.com/pavanracharla2-coder/digit-recognizer.git
   cd digit-recognizer
   ```

2. Set up a virtual environment:
   ```bash
   python -m venv venv && source venv/bin/activate
   ```
   On Windows:
   ```powershell
   venv\Scripts\activate
   ```

3. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Train the model (only needed once):
   ```bash
   python train_model.py
   ```

5. Start the app:
   ```bash
   python app.py
   ```

6. Open **http://127.0.0.1:5000** in your browser and start drawing!

If prediction reports that TensorFlow could not load its native runtime, check
whether Windows security policy blocks TensorFlow's native DLLs. Training the
model will not fix a blocked TensorFlow runtime.

## How It Works

1. You draw a digit on the black canvas.
2. Flask sends the image to Python, which shrinks and centers it to match the training data (`28x28` pixels).
3. The AI model looks at the image and picks the most likely digit from 0 to 9.
4. The app shows the guessed number and how confident it is.

# HANDWRITTERN-DIGIT-RECOGNITION-USING-ML
# HANDWRITTERN-DIGIT-RECOGNITION-USING-ML
