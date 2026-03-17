from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)  # allow frontend requests

model  = tf.keras.models.load_model("waste_classifier.h5")
LABELS = {0: "biodegradable", 1: "non_biodegradable"}

def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # shape: (1, 224, 224, 3)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_bytes = request.files["image"].read()
    arr  = preprocess(image_bytes)
    prob = float(model.predict(arr)[0][0])

    label      = LABELS[int(prob > 0.5)]
    confidence = round(prob if prob > 0.5 else 1 - prob, 4)

    return jsonify({
        "label":      label,
        "confidence": confidence,
        "message":    f"This waste is {label} with {confidence*100:.1f}% confidence"
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "running"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)