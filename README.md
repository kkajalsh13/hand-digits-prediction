# Handwritten Digit Predictor

A Streamlit app that predicts a handwritten digit (0–9) from an uploaded image.
It uses a PyTorch convolutional neural network defined in `model.py` and the
trained weights in `digit_cnn.pth`.

## Run the app

Use Python 3.10 or later. From the project root, install the dependencies and
start Streamlit:

```bash
python -m pip install streamlit torch pillow numpy pandas scikit-learn joblib
streamlit run app.py
```

Open the local URL printed by Streamlit, then upload an image in PNG, JPG,
JPEG, BMP, or WebP format. Use a clear image with one centered, high-contrast
digit for best results. The app displays the predicted digit, its confidence,
the processed model input, and probabilities for all classes.

The app converts the upload to grayscale, detects the digit and background
polarity, crops and centers the digit on an 8×8 canvas, then scales pixel
values to the range expected by the model. Inference runs on the CPU.

## Train the model

The training data is in `data/digits.csv`. It contains 64 pixel columns
(`pixel_0` through `pixel_63`) and a `label` column. Run training from the
project root:

```bash
python model.py
```

Training uses an 80%/20% train/test split for 10 epochs. It writes the updated
weights to `digit_cnn.pth` and training metrics to `training_history.csv` and
`training_history.npz`.

## Project files

- `app.py` — Streamlit upload, preprocessing, and prediction interface.
- `model.py` — CNN architecture and training script.
- `digit_cnn.pth` — saved model weights used by the app.
- `data/digits.csv` — labeled 8×8 digit dataset.