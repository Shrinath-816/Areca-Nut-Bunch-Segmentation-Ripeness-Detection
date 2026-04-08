import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Constants
IMG_SIZE = 100
HSV_MODEL_PATH = "D:/coding/MINI PROJECT - Copy/HSV/models/final_hsv.h5"
YCgCr_MODEL_PATH = 'models/final_ycgcr.h5'

# Preprocessing functions
def preprocess_image_hsv(image):
    """Preprocess an image for the HSV model."""
    img_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)  # Convert to HSV
    img_resized = cv2.resize(img_hsv, (IMG_SIZE, IMG_SIZE))  # Resize
    img_normalized = img_resized / 255.0  # Normalize
    return img_normalized

def preprocess_image_ycgcr(image):
    """Preprocess an image for the YCgCr model."""
    img_ycgcr = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)  # Convert to YCgCr
    img_resized = cv2.resize(img_ycgcr, (IMG_SIZE, IMG_SIZE))  # Resize
    img_normalized = img_resized / 255.0  # Normalize
    return img_normalized

# Prediction function
def predict_image(image, model, preprocess_fn):
    """Predict ripeness using the selected model and preprocessing function."""
    # Preprocess the image
    img = preprocess_fn(image)
    img_input = np.expand_dims(img, axis=0)  # Add batch dimension

    # Make prediction
    prediction = model.predict(img_input)
    result = 'Ripe' if prediction[0][0] >= 0.5 else 'Unripe'
    return result  # Return only the result (no confidence)

# Streamlit app
st.title("Arecanut Ripeness Prediction")
st.write("Select a color model, upload an image, and get a prediction.")

# Model selection
color_model = st.radio("Select a color model:", ["HSV", "YCgCr"])

# Load the appropriate model
if color_model == "HSV":
    model = load_model(HSV_MODEL_PATH)
    preprocess_fn = preprocess_image_hsv
elif color_model == "YCgCr":
    model = load_model(YCgCr_MODEL_PATH)
    preprocess_fn = preprocess_image_ycgcr

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)  # Decode to an image

    # Display the uploaded image
    st.image(image, channels="BGR", caption="Uploaded Image", use_column_width=True)

    # Make prediction
    result = predict_image(image, model, preprocess_fn)
    st.write(f"Prediction: {result}")  # Only display the result (Ripe/Unripe)