import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
import joblib

# Try to import TF loader only if needed
def _try_load_tf():
    try:
        from tensorflow.keras.models import load_model as tf_load_model
        return tf_load_model
    except Exception:
        return None

app = Flask(__name__)

# ---------------------------
# Model auto-detection
# ---------------------------
MODEL_FILE = None
for f in ["best_model_cnn_improved.h5"]:
    if os.path.exists(f):
        MODEL_FILE = f
        break

if MODEL_FILE is None:
    raise FileNotFoundError(
        "No trained model file found. Put one of these in the project folder: "
        "best_model_cnn.h5 / braille_model.h5 / best_model_svm.joblib / best_model_rf.joblib / best_model_knn.joblib"
    )

# load model and set MODEL_TYPE
model = None
MODEL_TYPE = None
if MODEL_FILE.endswith(".h5"):
    tf_loader = _try_load_tf()
    if tf_loader is None:
        raise RuntimeError("TensorFlow is not available to load *.h5 model. Install TF or use a *.joblib model.")
    model = tf_loader(MODEL_FILE)
    MODEL_TYPE = "CNN"
elif MODEL_FILE.endswith(".joblib"):
    model = joblib.load(MODEL_FILE)
    if "svm" in MODEL_FILE:
        MODEL_TYPE = "SVM"
    elif "rf" in MODEL_FILE:
        MODEL_TYPE = "RF"
    elif "knn" in MODEL_FILE:
        MODEL_TYPE = "KNN"
    else:
        MODEL_TYPE = "Traditional"
else:
    raise RuntimeError("Unsupported model file type.")

print(f"✅ Loaded model: {MODEL_FILE}  (type: {MODEL_TYPE})")

# ---------------------------
# Constants / labels
# ---------------------------
IMG_SIZE = 28
NUM_CLASSES = 26
index_to_char = {i: chr(97 + i) for i in range(NUM_CLASSES)}  # 0->'a', ..., 25->'z'

# ---------------------------
# Utils
# ---------------------------
def read_image_from_request(file_storage):
    if file_storage is None:
        return None
    file_bytes = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img

def preprocess_for_model(cell_bin):
    img = cv2.resize(cell_bin, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    _, img = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)
    img = img.astype("float32") / 255.0
    if MODEL_TYPE == "CNN":
        img = np.expand_dims(img, axis=(0, -1))  # (1,28,28,1)
    return img

def features_6dot(cell_bin):
    h, w = cell_bin.shape
    cell_h, cell_w = max(1, h // 3), max(1, w // 2)
    feats = []
    for r in range(3):
        for c in range(2):
            y0 = r * cell_h
            x0 = c * cell_w
            patch = cell_bin[y0:y0+cell_h, x0:x0+cell_w]
            mean_val = np.mean(patch) / 255.0
            dot = 1 if mean_val < 0.6 else 0
            feats.append(dot)
    return np.array(feats, dtype=np.float32).reshape(1, -1)

def predict_cell(cell_bin):
    if MODEL_TYPE == "CNN":
        x = preprocess_for_model(cell_bin)
        preds = model.predict(x, verbose=0)
        idx = int(np.argmax(preds, axis=1)[0])
        return index_to_char.get(idx, "?")
    else:
        x_bin = cv2.resize(cell_bin, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        _, x_bin = cv2.threshold(x_bin, 50, 255, cv2.THRESH_BINARY)
        feats = features_6dot(x_bin)
        idx = int(model.predict(feats)[0])
        return index_to_char.get(idx, "?")

# ---------------------------
# New segmentation approach
# ---------------------------
def segment_sentence_into_cells(img_bgr):
    """
    Segments Braille line into individual cells (characters).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Threshold (invert: dots=white, background=black)
    _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

    # SMALLER kernel so letters don't merge
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cells = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 10 or h < 10:  # ignore small noise
            continue

        # --- NEW STEP: if a box is too wide, split it into multiple cells ---
        avg_cell_w = h * 0.7   # heuristic: Braille cells are ~taller than wide
        if w > avg_cell_w * 1.5:  # if bounding box too wide
            # split into chunks of avg_cell_w
            num_splits = int(round(w / avg_cell_w))
            step = w // num_splits
            for i in range(num_splits):
                x0 = x + i * step
                roi = binary[y:y+h, x0:x0+step]
                roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
                cells.append((x0, roi))
        else:
            roi = binary[y:y+h, x:x+w]
            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            cells.append((x, roi))

    # Sort left-to-right
    cells = sorted(cells, key=lambda c: c[0])
    crops = [c[1] for c in cells]

    print(f"⬛ Detected {len(crops)} cells (characters)")
    return crops


# ---------------------------
# Flask routes
# ---------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/", methods=["POST"])
def predict():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file uploaded"}), 400

    img = read_image_from_request(f)
    if img is None:
        return jsonify({"error": "Failed to decode image"}), 400

    # Segment into cells
    cells = segment_sentence_into_cells(img)
    if len(cells) == 0:
        return jsonify({"prediction": "", "cells": 0, "note": "No cells detected"}), 200

    # Predict characters
    chars = [predict_cell(c) for c in cells]
    sentence = "".join(chars)

    print(f"📝 Prediction (cells={len(cells)}): {sentence}")
    return jsonify({"prediction": sentence, "cells": len(cells)}), 200

@app.route("/favicon.ico")
def favicon():
    return ("", 204)

if __name__ == "__main__":
    app.run(debug=True)
