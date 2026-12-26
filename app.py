from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from model import DigitCNN


MODEL_PATH = Path(__file__).resolve().parent / "digit_cnn.pth"
IMAGE_SIZE = 8


@st.cache_resource
def load_model() -> DigitCNN:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model weights were not found at {MODEL_PATH}.")

    model = DigitCNN()
    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_image(image: Image.Image) -> np.ndarray:
    grayscale = ImageOps.grayscale(ImageOps.exif_transpose(image))
    pixels = np.asarray(grayscale, dtype=np.uint8)

    border = np.concatenate(
        (pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1])
    )
    if np.median(border) > 127:
        pixels = 255 - pixels

    threshold = max(16, int(pixels.max() * 0.12))
    rows, columns = np.where(pixels > threshold)
    if rows.size == 0:
        raise ValueError("No digit was detected. Upload an image with a visible digit.")

    cropped = Image.fromarray(
        pixels[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    )
    cropped.thumbnail((6, 6), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
    offset = ((IMAGE_SIZE - cropped.width) // 2, (IMAGE_SIZE - cropped.height) // 2)
    canvas.paste(cropped, offset)

    return np.asarray(canvas, dtype=np.float32)[None, None, :, :] / 255.0


st.set_page_config(page_title="Handwritten Digit Predictor", page_icon="✍️")
st.title("Handwritten Digit Predictor")
st.write(
    "Upload an image of one handwritten digit. For best results, use a clear, "
    "high-contrast image with the digit centered."
)

uploaded_file = st.file_uploader(
    "Choose a digit image",
    type=("png", "jpg", "jpeg", "bmp", "webp"),
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        input_tensor = torch.from_numpy(preprocess_image(image))
    except OSError:
        st.error("This file could not be opened as a valid image.")
    except ValueError as error:
        st.error(str(error))
    else:
        try:
            model = load_model()
        except (FileNotFoundError, RuntimeError, OSError) as error:
            st.error(f"Could not load the digit prediction model: {error}")
        else:
            with torch.inference_mode():
                probabilities = torch.softmax(model(input_tensor), dim=1)[0]
            prediction = int(probabilities.argmax().item())
            confidence = float(probabilities[prediction].item())

            preview_col, result_col = st.columns(2)
            with preview_col:
                st.subheader("Processed input")
                preview = Image.fromarray((input_tensor[0, 0].numpy() * 255).astype(np.uint8))
                st.image(preview.resize((160, 160), Image.Resampling.NEAREST), width=160)
            with result_col:
                st.subheader("Prediction")
                st.metric("Digit", prediction, f"{confidence:.1%} confidence")

            st.subheader("Class probabilities")
            st.bar_chart(
                {
                    "Probability": probabilities.numpy(),
                },
                x_label="Digit",
                y_label="Probability",
            )