import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("brain_tumor_model.h5")

model = load_model()

st.title("🧠 Brain Tumor Detection App")

uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

def preprocess(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image")

    img_array = preprocess(img)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        result = "Tumor Detected ❌"
    else:
        result = "No Tumor ✅"

    st.subheader("Result:")
    st.write(result)
    st.write(f"Confidence: {prediction:.2f}")