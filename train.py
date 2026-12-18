"""
Training: Klasifikasi Sampah Organik vs Anorganik
Transfer Learning MobileNetV2
Dataset: https://www.kaggle.com/datasets/techsash/waste-classification-data

Struktur dataset (setelah di-extract):
DATASET/
 ├── TRAIN/ (O = Organic, R = Recyclable)
 └── TEST/  (O, R)
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report, confusion_matrix

# ====================== KONFIGURASI ======================
DATA_DIR = "DATASET"          # folder hasil extract dataset Kaggle
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 8               # tahap 1: latih head saja
EPOCHS_FINE = 7               # tahap 2: fine-tuning
SEED = 42
MODEL_PATH = "models/mobilenetv2_waste.keras"
CLASS_PATH = "models/class_names.json"
os.makedirs("models", exist_ok=True)

# ====================== DOWNLOAD (opsional) ======================
if not os.path.isdir(DATA_DIR):
    print("Folder DATASET tidak ditemukan, mencoba download via kagglehub...")
    import kagglehub
    path = kagglehub.dataset_download("techsash/waste-classification-data")
    print("Dataset di:", path)
    # cari folder yang berisi TRAIN & TEST
    for root, dirs, _ in os.walk(path):
        if "TRAIN" in dirs and "TEST" in dirs:
            DATA_DIR = root
            break
print("Menggunakan dataset:", DATA_DIR)

train_dir = os.path.join(DATA_DIR, "TRAIN")
test_dir = os.path.join(DATA_DIR, "TEST")

# ====================== LOAD DATA ======================
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary")
val_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary")
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="binary", shuffle=False)

class_names = train_ds.class_names          # ['O', 'R']
print("Kelas:", class_names)
with open(CLASS_PATH, "w") as f:
    json.dump(class_names, f)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# ====================== MODEL ======================
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
], name="augmentation")

base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False,
                         weights="imagenet")
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = augmentation(inputs)
x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)   # preprocessing MobileNetV2 ([-1, 1])
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)  # probabilitas kelas 'R'
model = models.Model(inputs, outputs)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                     restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                         patience=2, min_lr=1e-7),
]

# ---------- Tahap 1: Feature extraction ----------
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
h1 = model.fit(train_ds, validation_data=val_ds,
               epochs=EPOCHS_HEAD, callbacks=callbacks)

# ---------- Tahap 2: Fine-tuning ----------
base_model.trainable = True
for layer in base_model.layers[:-30]:          # bekukan layer awal
    layer.trainable = False
for layer in base_model.layers:                # BatchNorm tetap beku
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="binary_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds,
               epochs=EPOCHS_HEAD + EPOCHS_FINE, initial_epoch=len(h1.epoch),
               callbacks=callbacks)

# ====================== EVALUASI ======================
loss, acc = model.evaluate(test_ds)
print(f"\nTest Accuracy: {acc:.4f} | Test Loss: {loss:.4f}")

y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel().astype(int)
y_pred = (model.predict(test_ds).ravel() >= 0.5).astype(int)
print(classification_report(y_true, y_pred,
                            target_names=["Organik (O)", "Anorganik (R)"]))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Organik", "Anorganik"],
            yticklabels=["Organik", "Anorganik"])
plt.xlabel("Prediksi"); plt.ylabel("Aktual"); plt.title("Confusion Matrix")
plt.tight_layout(); plt.savefig("models/confusion_matrix.png", dpi=150)

acc_all = h1.history["accuracy"] + h2.history["accuracy"]
val_all = h1.history["val_accuracy"] + h2.history["val_accuracy"]
loss_all = h1.history["loss"] + h2.history["loss"]
vloss_all = h1.history["val_loss"] + h2.history["val_loss"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(acc_all, label="Train"); ax[0].plot(val_all, label="Val")
ax[0].set_title("Akurasi"); ax[0].legend()
ax[1].plot(loss_all, label="Train"); ax[1].plot(vloss_all, label="Val")
ax[1].set_title("Loss"); ax[1].legend()
plt.tight_layout(); plt.savefig("models/training_history.png", dpi=150)

model.save(MODEL_PATH)
print("Model tersimpan di:", MODEL_PATH)
