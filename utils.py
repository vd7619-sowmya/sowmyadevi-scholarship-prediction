import joblib
import json
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

MODELS_DIR = Path(__file__).resolve().parent / "models"
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
PREPROCESS_PATH = MODELS_DIR / "preprocess.pkl"

def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)

def load_preprocess():
    return joblib.load(PREPROCESS_PATH)

def load_model_by_config(cfg):
    model_type = cfg["best_model"]["type"]
    path = MODELS_DIR / cfg["best_model"]["path"]
    if model_type == "keras":
        model = keras.models.load_model(path)
        return model, "keras"
    else:
        model = joblib.load(path)
        return model, "sklearn"

def predict_proba(model, model_kind, X):
    if model_kind == "keras":
        # Keras model outputs probability via sigmoid
        proba = model.predict(X, verbose=0).reshape(-1, 1)
        return np.hstack([1 - proba, proba])  # to mimic sklearn shape (n,2)
    else:
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        # Fallback for models without predict_proba
        pred = model.predict(X).reshape(-1, 1)
        return np.hstack([1 - pred, pred])