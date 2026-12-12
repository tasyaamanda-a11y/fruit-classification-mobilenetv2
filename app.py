import json
import numpy as np
import tensorflow as tf
import gradio as gr
from PIL import ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

model = tf.keras.models.load_model("fruit_classifier.keras")
with open("class_names.json") as f:
    class_names = json.load(f)


def predict(img):
    if img is None:
        return None
    # Pra-pemrosesan sama seperti saat pelatihan: koreksi EXIF, RGB, resize_with_pad 224x224
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = tf.image.resize_with_pad(np.array(img), 224, 224).numpy().astype("float32")
    # Normalisasi dilakukan di dalam model, jadi input tetap skala 0-255
    probs = model.predict(arr[None], verbose=0)[0]
    return {class_names[i]: float(p) for i, p in enumerate(probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Foto buah"),
    outputs=gr.Label(num_top_classes=3, label="Prediksi"),
    title="Klasifikasi Buah Segar (Apel / Jeruk / Pisang)",
)

if __name__ == "__main__":
    demo.launch()
