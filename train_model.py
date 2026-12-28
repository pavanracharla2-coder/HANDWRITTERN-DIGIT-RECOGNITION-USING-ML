"""Train a Convolutional Neural Network (CNN) on the MNIST dataset.

Saves the trained model to ``model/digit_cnn.keras`` and prints test accuracy
along with a confusion matrix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "digit_cnn.keras"
BATCH_SIZE = 128
EPOCHS = 15
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42


def load_data() -> tuple[
    tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
]:
    """Load and normalize the MNIST dataset into (28, 28, 1) float32 tensors."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Scale pixel intensities to [0, 1] and add the channel dimension.
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return (x_train, y_train), (x_test, y_test)


def build_model() -> keras.Model:
    """Construct the CNN with light in-graph data augmentation."""
    data_augmentation = keras.Sequential(
        [
            layers.RandomRotation(0.06, fill_mode="constant", fill_value=0.0),
            layers.RandomTranslation(
                height_factor=0.08,
                width_factor=0.08,
                fill_mode="constant",
                fill_value=0.0,
            ),
            layers.RandomZoom(0.08, fill_mode="constant", fill_value=0.0),
        ],
        name="data_augmentation",
    )

    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            data_augmentation,
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dense(10, activation="softmax"),
        ],
        name="digit_cnn",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_model(model: keras.Model, x_test: np.ndarray, y_test: np.ndarray) -> None:
    """Print test accuracy, classification report, and confusion matrix."""
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_acc * 100:.2f}%")

    probabilities = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))


def main() -> None:
    """Load MNIST, train the CNN, evaluate it, and save the model."""
    keras.utils.set_random_seed(RANDOM_SEED)
    print("TensorFlow version:", tf.__version__)

    (x_train, y_train), (x_test, y_test) = load_data()
    print(f"Training samples: {x_train.shape[0]} | Test samples: {x_test.shape[0]}")

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print(f"\nTraining for up to {EPOCHS} epochs...")
    model.fit(
        x_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1,
    )

    evaluate_model(model, x_test, y_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\nSaved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    main()

