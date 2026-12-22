import os
import json
import io
import time
import numpy as np
import tensorflow as tf

# Threading — TF import ke baad, kisi bhi op se pehle
tf.config.threading.set_intra_op_parallelism_threads(os.cpu_count())
tf.config.threading.set_inter_op_parallelism_threads(2)

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(title="AgriConnect AI Service")

MODEL_PATH = "models/plant_model_38.keras"
CLASSES_PATH = "models/class_names_38.json"

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASSES_PATH, "r") as file:
    class_names = json.load(file)

# Model summary — total params
model.summary()

# Compiled inference function — fixed input signature
@tf.function(input_signature=[tf.TensorSpec([1, 160, 160, 3], tf.float32)])
def infer(x):
    return model(x, training=False)

# Warm-up — 3x taake graph + kernels ready ho jayein
dummy = tf.zeros((1, 160, 160, 3), dtype=tf.float32)
for _ in range(3):
    infer(dummy)
print("Model warm-up complete")


@app.get("/")
def home():
    return {"message": "AgriConnect AI Service is running"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "classes": len(class_names),
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    allowed_types = (
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/pjpeg",
        "image/jfif",
        "application/octet-stream",
    )
    allowed_exts = (".jpg", ".jpeg", ".png", ".webp", ".jfif")

    content_type_ok = file.content_type in allowed_types
    extension_ok = bool(file.filename) and file.filename.lower().endswith(allowed_exts)

    if not (content_type_ok or extension_ok):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image (jpg, jpeg, png, webp, jfif)",
        )

    t0 = time.perf_counter()

    try:
        contents = file.file.read()

        image = Image.open(io.BytesIO(contents))
        if image.mode == "RGBA":
            bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(bg, image).convert("RGB")
        else:
            image = image.convert("RGB")

        image = image.resize((160, 160))
        image_array = np.expand_dims(np.array(image, dtype=np.float32), axis=0)

        t1 = time.perf_counter()

        predictions = infer(tf.constant(image_array)).numpy()[0]

        t2 = time.perf_counter()
        print(f"DEBUG preprocess: {t1-t0:.3f}s | predict: {t2-t1:.3f}s")

        predicted_index = int(np.argmax(predictions))
        confidence = float(predictions[predicted_index])
        predicted_class = class_names[predicted_index]

        return {
            "success": True,
            "prediction": predicted_class,
            "confidence": round(confidence * 100, 2),
            "message": "Prediction generated successfully",
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
    

    