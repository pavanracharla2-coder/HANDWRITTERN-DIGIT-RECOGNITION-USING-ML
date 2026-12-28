"""Flask server for the Handwritten Digit Recognizer web application."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
import numpy as np
from utils import preprocess_base64

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "digit_cnn.keras"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload safety limit


def load_cnn_model() -> Any | None:
    """Load the trained Keras model once at startup."""
    global MODEL_ERROR

    if not MODEL_PATH.exists():
        MODEL_ERROR = (
            "The trained model is missing. Run 'python train_model.py' in an "
            "environment where TensorFlow 2.17 can load its native runtime, then "
            "restart the app."
        )
        logger.warning("Model file not found at %s.", MODEL_PATH)
        return None

    try:
        from tensorflow import keras

        logger.info("Loading model from %s...", MODEL_PATH)
        return keras.models.load_model(MODEL_PATH)
    except Exception:
        MODEL_ERROR = (
            "TensorFlow could not load its native runtime. Windows may be blocking "
            "the TensorFlow DLL; run this app in an environment where TensorFlow "
            "2.17 is allowed."
        )
        logger.exception("TensorFlow model could not be loaded.")
        return None


MODEL_ERROR: str | None = None
MODEL = load_cnn_model()


@app.route("/", methods=["GET"])
def index():
    """Serve the main web interface."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for deployments."""
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


@app.route("/predict", methods=["POST"])
def predict():
    """Predict a drawn or uploaded digit from a base64 PNG/JPEG data URL."""
    if MODEL is None:
        return (
            jsonify(
                {
                    "error": (
                        MODEL_ERROR
                        or "The trained model could not be loaded. Check the server log."
                    )
                }
            ),
            503,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return (
            jsonify({"error": "Request must be JSON containing an 'image' field."}),
            400,
        )

    try:
        processed = preprocess_base64(payload["image"])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Unexpected error during image preprocessing.")
        return jsonify({"error": "Failed to process the submitted image."}), 400

    try:
        raw_probs = MODEL.predict(processed, verbose=0)[0]
        probabilities = [float(p) for p in raw_probs]
        prediction = int(np.argmax(raw_probs))
        confidence = float(raw_probs[prediction])
    except Exception:
        logger.exception("Unexpected error during model inference.")
        return jsonify({"error": "Model prediction failed. Please try again."}), 500

    return jsonify(
        {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": probabilities,
        }
    )


@app.errorhandler(413)
def payload_too_large(_error):
    """Return JSON error when uploaded payload exceeds MAX_CONTENT_LENGTH."""
    return jsonify({"error": "Image payload is too large (max 5 MB)."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=port, debug=debug)

