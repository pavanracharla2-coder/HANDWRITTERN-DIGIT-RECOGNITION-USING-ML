"""Image preprocessing utilities for the Handwritten Digit Recognizer."""

from __future__ import annotations

import base64
import binascii
import io
import re
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DATA_URL_PATTERN = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", re.DOTALL)


def decode_base64_image(data_url: str) -> Image.Image:
    """Decode a base64 image data URL (or raw base64 string) into a PIL Image."""
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("No image data provided.")

    raw_data = data_url.strip()
    match = DATA_URL_PATTERN.match(raw_data)
    if match:
        raw_data = match.group(1)

    try:
        image_bytes = base64.b64decode(raw_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image encoding.") from exc

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded data is not a valid image.") from exc

    return image


def _ensure_white_on_black(gray_array: np.ndarray) -> np.ndarray:
    """Ensure the digit is bright on a dark background (MNIST convention).

    Uploaded images (e.g., black ink on white paper) are automatically inverted.
    """
    # Estimate background brightness using border pixels.
    border_pixels = np.concatenate(
        [gray_array[0, :], gray_array[-1, :], gray_array[:, 0], gray_array[:, -1]]
    )
    if float(np.mean(border_pixels)) > 127.0:
        gray_array = 255.0 - gray_array
    return gray_array


def _center_by_mass(canvas: np.ndarray) -> np.ndarray:
    """Shift a 28x28 grayscale image so its center of mass sits at the center."""
    total_mass = float(np.sum(canvas))
    if total_mass == 0.0:
        return canvas

    y_indices, x_indices = np.indices(canvas.shape)
    cy = float(np.sum(y_indices * canvas)) / total_mass
    cx = float(np.sum(x_indices * canvas)) / total_mass

    shift_y = int(round(13.5 - cy))
    shift_x = int(round(13.5 - cx))

    shifted = np.zeros_like(canvas)
    h, w = canvas.shape

    src_y_start = max(0, -shift_y)
    src_y_end = min(h, h - shift_y)
    src_x_start = max(0, -shift_x)
    src_x_end = min(w, w - shift_x)

    dst_y_start = max(0, shift_y)
    dst_y_end = min(h, h + shift_y)
    dst_x_start = max(0, shift_x)
    dst_x_end = min(w, w + shift_x)

    if src_y_start < src_y_end and src_x_start < src_x_end:
        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = canvas[
            src_y_start:src_y_end, src_x_start:src_x_end
        ]

    return shifted


def _resize_to_fit(image: Image.Image, target_size: int = 20) -> Image.Image:
    """Resize image so its longest side equals target_size, preserving aspect ratio."""
    width, height = image.size
    if width == 0 or height == 0:
        raise ValueError("Image has zero dimension after cropping.")

    if width >= height:
        new_width = target_size
        new_height = max(1, int(round(height * target_size / width)))
    else:
        new_height = target_size
        new_width = max(1, int(round(width * target_size / height)))

    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def _crop_to_bounding_box(
    gray_array: np.ndarray, threshold: float = 15.0
) -> Tuple[np.ndarray, bool]:
    """Crop the array to the bounding box of foreground pixels.

    Returns a tuple of (cropped_array, is_empty).
    """
    mask = gray_array > threshold
    if not np.any(mask):
        return gray_array, True

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    return gray_array[rmin : rmax + 1, cmin : cmax + 1], False


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert a PIL image into an MNIST-style (1, 28, 28, 1) float32 tensor.

    Pipeline:
    1. Convert to grayscale (flattening alpha onto a black background if present).
    2. Invert automatically if the image has a light background.
    3. Crop tightly to the digit bounding box.
    4. Resize so the longest side is 20px (keeping aspect ratio).
    5. Paste onto a 28x28 black canvas and center by center of mass.
    6. Normalize pixel values to [0, 1].
    """
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        image = Image.alpha_composite(background, rgba).convert("L")
    else:
        image = ImageOps.grayscale(image)

    gray_array = np.array(image, dtype=np.float32)
    gray_array = _ensure_white_on_black(gray_array)

    cropped, is_empty = _crop_to_bounding_box(gray_array)
    if is_empty:
        raise ValueError("Canvas is empty. Please draw a digit before predicting.")

    cropped_img = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8), mode="L")
    resized_img = _resize_to_fit(cropped_img, target_size=20)
    resized_array = np.array(resized_img, dtype=np.float32)

    # Paste centered initially before applying center-of-mass adjustment.
    canvas = np.zeros((28, 28), dtype=np.float32)
    h, w = resized_array.shape
    y_offset = (28 - h) // 2
    x_offset = (28 - w) // 2
    canvas[y_offset : y_offset + h, x_offset : x_offset + w] = resized_array

    canvas = _center_by_mass(canvas)

    # Normalize to [0, 1] and add batch and channel dimensions.
    normalized = np.clip(canvas / 255.0, 0.0, 1.0)
    return normalized.reshape(1, 28, 28, 1)


def preprocess_base64(data_url: str) -> np.ndarray:
    """Decode a base64 image data URL and preprocess it for the CNN model."""
    image = decode_base64_image(data_url)
    return preprocess_image(image)

