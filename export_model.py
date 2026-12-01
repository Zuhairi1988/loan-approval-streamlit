"""
Tukar model.pkl + Scaler.pkl kepada web/model.js supaya model boleh jalan
terus dalam browser (Vercel) tanpa Python.

Run:
    python export_model.py
"""
import json
import os

import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "web", "model.js")

search = joblib.load(os.path.join(HERE, "model.pkl"))
scaler = joblib.load(os.path.join(HERE, "Scaler.pkl"))
model = search.best_estimator_  # SVC(kernel="linear")

assert model.kernel == "linear", "Hanya model linear boleh ditukar terus kepada formula"

data = {
    "type": type(model).__name__,
    "params": {k: str(v) for k, v in search.best_params_.items()},
    "features": list(scaler.feature_names_in_),  # susunan masa training
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": model.coef_[0].tolist(),
    "intercept": float(model.intercept_[0]),
    "classes": [int(c) for c in model.classes_],
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("window.MODEL = " + json.dumps(data, indent=1) + ";\n")

print("Disimpan:", OUT)
print("Ciri    :", data["features"])
