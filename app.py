import streamlit as st
import tensorflow as tf
import json
from PIL import Image
st.title("plant_disease_detector")

@st.cache_resource
def load_assets():
    model=tf.keras.models.load_model("plant_disease_model.keras")
    with open("class_names.json","r",encoding="utf-8") as f:
        class_names=json.load(f)
    return model,class_names
model,class_names=load_assets()
uploadfile=st.file_uploader("upload a leaf image" , type=["jpeg","png","jpg"], key="uploadl")
if uploadfile is not None:
    st.image(uploadfile, caption="Uploaded image", use_container_width=True)

    if st.button("Predict disease", key="predict_btn"):
        image = Image.open(uploadfile).convert("RGB")
        image = tf.image.resize(image, [128, 128])
        image = tf.cast(image, tf.float32) / 255.0
        img_data = tf.expand_dims(image, axis=0)

        preds = model(img_data, training=False)
        ind = int(tf.argmax(preds, axis=1)[0])
        confidence = float(preds[0][ind]) * 100

        st.success(f"Prediction: {class_names[ind]}")
        st.write(f"Confidence: {confidence:.2f}%")       