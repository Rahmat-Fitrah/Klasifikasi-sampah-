"""
Web App Streamlit: Klasifikasi Sampah Organik & Anorganik
Model: MobileNetV2 (Transfer Learning)
Jalankan: streamlit run app.py
"""
import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/mobilenetv2_waste.keras"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️", layout="centered")


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def predict(model, image: Image.Image):
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)  # preprocessing ada di dalam model
    prob_r = float(model.predict(arr, verbose=0)[0][0])            # probabilitas Anorganik (R)
    if prob_r >= 0.5:
        return "Anorganik", prob_r
    return "Organik", 1 - prob_r


# ====================== SIDEBAR ======================
with st.sidebar:
    st.header("ℹ️ Tentang Sistem")
    st.write(
        "Sistem klasifikasi sampah **organik** dan **anorganik** berbasis web "
        "menggunakan *Transfer Learning* **MobileNetV2**."
    )
    st.markdown("**Dataset:** Waste Classification Data (Kaggle)")
    st.markdown("**Kelas:**\n- 🍃 Organik (O)\n- ♻️ Anorganik / Recyclable (R)")
    st.divider()
    threshold_info = st.checkbox("Tampilkan detail probabilitas", value=True)

# ====================== HEADER ======================
st.title("♻️ Klasifikasi Sampah Organik & Anorganik")
st.caption("Transfer Learning MobileNetV2 • Streamlit")

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model tidak ditemukan di `{MODEL_PATH}`. "
        "Jalankan dulu `python train.py` untuk melatih model."
    )
    st.stop()

model = load_model()

# ====================== INPUT ======================
tab_upload, tab_camera = st.tabs(["📁 Upload Gambar", "📷 Kamera"])
image = None

with tab_upload:
    file = st.file_uploader("Pilih gambar sampah", type=["jpg", "jpeg", "png"])
    if file:
        image = Image.open(file)

with tab_camera:
    cam = st.camera_input("Ambil foto sampah")
    if cam:
        image = Image.open(cam)

# ====================== HASIL ======================
if image is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Gambar input", use_container_width=True)

    with st.spinner("Menganalisis..."):
        label, conf = predict(model, image)

    with col2:
        st.subheader("Hasil Prediksi")
        if label == "Organik":
            st.success(f"🍃 **{label}**")
            st.info("Contoh penanganan: kompos, pakan ternak, biogas.")
        else:
            st.warning(f"♻️ **{label}**")
            st.info("Contoh penanganan: daur ulang, bank sampah, pemilahan plastik/kertas/logam.")
        st.metric("Tingkat keyakinan", f"{conf * 100:.2f}%")
        st.progress(min(conf, 1.0))

        if threshold_info:
            p_an = conf if label == "Anorganik" else 1 - conf
            st.write(f"Organik: **{(1 - p_an) * 100:.2f}%**")
            st.write(f"Anorganik: **{p_an * 100:.2f}%**")

    if conf < 0.7:
        st.caption("⚠️ Keyakinan rendah, coba gambar dengan pencahayaan lebih baik / objek lebih jelas.")
else:
    st.info("Silakan upload gambar atau ambil foto untuk memulai.")
