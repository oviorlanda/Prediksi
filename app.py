import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import requests
import os

# ---------------------------
# Judul Aplikasi
# ---------------------------
st.title("🐶🐱 Prediksi Anjing vs Kucing")
st.write("Upload gambar kucing atau anjing, lalu model akan memprediksi jenisnya.")

# ---------------------------
# 1. Download & Load Model
# ---------------------------
MODEL_PATH = "cnn_scratch_best.h5"

if not os.path.exists(MODEL_PATH):
    with st.spinner("Mengunduh model dari Hugging Face..."):
        url = "https://huggingface.co/Oviorlanda/Prediksi/resolve/main/cnn_scratch_best%20(1).h5"
        r = requests.get(url, stream=True)
        with open(MODEL_PATH, "wb") as f:
            f.write(r.content)

# Load model
model = load_model(MODEL_PATH)

# ---------------------------
# 2. Upload Gambar
# ---------------------------
uploaded_file = st.file_uploader("Upload gambar kucing/anjing", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Baca gambar
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="📷 Gambar yang diupload", use_column_width=True)

    # ---------------------------
    # 3. Preprocessing
    # ---------------------------
    img_resized = image.resize((150, 150))   # ukuran sesuai training
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # tambah dimensi batch

    # ---------------------------
    # 4. Prediksi
    # ---------------------------
    with st.spinner("🔮 Memproses gambar..."):
        prediction = model.predict(img_array)[0][0]

    label = "🐶 Anjing" if prediction > 0.5 else "🐱 Kucing"
    prob = prediction if prediction > 0.5 else 1 - prediction

    # ---------------------------
    # 5. Hasil Prediksi
    # ---------------------------
    st.subheader(f"Hasil Prediksi: {label}")
    st.write(f"Probabilitas: **{prob:.2f}**")
