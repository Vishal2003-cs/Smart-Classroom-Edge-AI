import os
import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, jsonify
from flask_cors import CORS

# -----------------------------
# Flask App
# -----------------------------
app = Flask(__name__)
CORS(app)

# -----------------------------
# Load Labels
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "model", "labels.txt"), "r") as f:
    labels = [line.strip().split(" ", 1)[1] for line in f]

# -----------------------------
# Load TensorFlow Lite Model
# -----------------------------
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.tflite")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("✅ TensorFlow Lite model loaded")

# -----------------------------
# Open Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open webcam")
else:
    print("✅ Webcam started")

# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def home():
    return "Smart Classroom AI Server Running"

# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/prediction")
def prediction():

    ret, frame = cap.read()

    if not ret:
        return jsonify({
            "occupancy": "Camera Error",
            "confidence": 0
        })

    # Resize image
    img = cv2.resize(frame, (224, 224))

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize
    img = img.astype(np.float32) / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Run TensorFlow Lite
    interpreter.set_tensor(input_details[0]["index"], img)
    interpreter.invoke()

    prediction = interpreter.get_tensor(output_details[0]["index"])[0]

    class_id = np.argmax(prediction)

    label = labels[class_id]

    confidence = float(prediction[class_id] * 100)

    # AC Recommendation
    if label == "LOW":
        ac = "OFF"
    elif label == "MEDIUM":
        ac = "24°C"
    else:
        ac = "20°C"

    print(f"{label} ({confidence:.2f}%)")

    return jsonify({
        "occupancy": label,
        "confidence": round(confidence, 2),
        "ac": ac
    })

# -----------------------------
# Run Flask
# -----------------------------
if __name__ == "__main__":
    try:
        app.run(debug=True)
    finally:
        cap.release()
       # cv2.destroyAllWindows()