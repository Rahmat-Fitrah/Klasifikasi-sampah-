# Klasifikasi Sampah Organik & Anorganik (MobileNetV2 + Streamlit)

## Struktur
```
waste-classifier/
├── .streamlit/config.toml
├── DATASET/            <- hasil extract dataset Kaggle (TRAIN, TEST)
├── models/             <- model & grafik hasil training
├── app.py              <- aplikasi web Streamlit
├── train.py            <- training transfer learning
└── requirements.txt
```

## Langkah di VS Code
1. Buka folder project di VS Code, lalu terminal:
   ```
   python -m venv venv
   venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
   pip install -r requirements.txt
   ```
2. Download dataset dari Kaggle, extract sehingga ada `DATASET/TRAIN` dan `DATASET/TEST`
   (jika folder tidak ada, `train.py` akan mencoba download otomatis via kagglehub).
3. Training: `python train.py`
4. Jalankan web: `streamlit run app.py`
