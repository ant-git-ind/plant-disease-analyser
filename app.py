import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Load the trained CNN
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.keras")

model = load_model()

# Load the class names
with open("class_names.json", "r") as file:
    class_names = json.load(file)

# Website title
st.title("Plant Disease Detection")
st.write("Upload a leaf image to detect its possible disease.")

# Upload an image
uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open and display the image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded leaf", width=300)

    if st.button("Detect Disease"):

        # Prepare the image for the CNN
        resized_image = image.resize((128, 128))
        image_array = np.array(resized_image, dtype="float32") / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        # Make the prediction
        prediction = model.predict(image_array, verbose=0)[0]

        # Find the highest probability
        index = np.argmax(prediction)
        disease = class_names[index]
        confidence = prediction[index] * 100

        # Display the result
        st.success("Predicted class: " + disease)
        st.write("Confidence:", round(float(confidence), 2), "%")