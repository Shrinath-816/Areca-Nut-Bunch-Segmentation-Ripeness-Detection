import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model('models/final_hsv.h5')

# Image size (same as training)
IMG_SIZE = 100

def preprocess_image(image):
    """
    Preprocess an uploaded image:
    - Convert to HSV color space
    - Resize to match the input size
    - Normalize pixel values
    """
    img_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)  # Convert to HSV
    img_resized = cv2.resize(img_hsv, (IMG_SIZE, IMG_SIZE))  # Resize to (100, 100)
    img_normalized = img_resized / 255.0  # Normalize to [0, 1]
    return img_normalized

def predict_image(image):
    """
    Predict whether an arecanut bunch is ripe or unripe.
    """
    # Preprocess the image
    img = preprocess_image(image)

    # Add batch dimension: (1, 100, 100, 3)
    img_input = np.expand_dims(img, axis=0)

    # Make prediction
    prediction = model.predict(img_input)
    result = 'Ripe' if prediction[0][0] >= 0.5 else 'Unripe'

    return result

# Streamlit app
st.title("Arecanut Ripeness Prediction")
st.write("Upload an image to determine whether the arecanut bunch is ripe or unripe.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)  # Decode to an image

    # Display the uploaded image
    st.image(image, channels="BGR", caption="Uploaded Image", use_column_width=True)

    # Make prediction
    result = predict_image(image)
    st.write(f"Prediction: *{result}*")