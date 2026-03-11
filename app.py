import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from utils.preprocess import preprocess_image

st.set_page_config(page_title="Digit Recognizer", layout="centered")

st.title("✍️ Handwritten Digit Recognizer")
st.write("Upload an image of a handwritten digit (0–9)")

# Load trained model
model = tf.keras.models.load_model("model/mnist_cnn.h5")

uploaded_file = st.file_uploader(
    "Upload Digit Image",
    type=["png","jpg","jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", width=200)

    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image)

    digit = np.argmax(prediction)

    confidence = np.max(prediction)

    st.success(f"Predicted Digit: {digit}")

    st.write(f"Confidence: {confidence:.2f}")