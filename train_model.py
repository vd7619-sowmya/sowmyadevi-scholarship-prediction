import os, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import joblib

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "scholarship_data.csv"
MODELS_DIR = Path(__file__).resolve().parent / "models"
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
MODELS_DIR.mkdir(exist_ok=True)

# --------------------- Load Data ---------------------
df = pd.read_csv(DATA_PATH)

target_col = "Scholarship"
categorical = ["Gender", "Urban_Rural", "State"]
numerical = ["GPA", "SSC_Percentage", "HSC_Percentage", "Attendance",
             "Family_Income_LPA", "Extracurricular_Score", "Recommendation_Score"]

X = df[categorical + numerical]
y = df[target_col].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------- Preprocess ---------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", Pipeline([("scaler", StandardScaler())]), numerical),
    ]
)

# Fit preprocess on training set
preprocessor.fit(X_train)
joblib.dump(preprocessor, MODELS_DIR / "preprocess.pkl")

# Transform for sklearn models
X_train_t = preprocessor.transform(X_train)
X_test_t = preprocessor.transform(X_test)

results = {}

# --------------------- Logistic Regression ---------------------
lr = LogisticRegression(max_iter=200)
lr.fit(X_train_t, y_train)
lr_pred = lr.predict(X_test_t)
if hasattr(lr, "predict_proba"):
    lr_proba = lr.predict_proba(X_test_t)[:, 1]
else:
    lr_proba = lr_pred

results["logreg"] = {
    "model": lr,
    "metrics": {
        "accuracy": float(accuracy_score(y_test, lr_pred)),
        "precision": float(precision_score(y_test, lr_pred)),
        "recall": float(recall_score(y_test, lr_pred)),
        "roc_auc": float(roc_auc_score(y_test, lr_proba)),
    },
    "type": "sklearn",
    "path": "logreg.pkl",
}

# --------------------- Decision Tree ---------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_t, y_train)
dt_pred = dt.predict(X_test_t)
dt_proba = dt.predict_proba(X_test_t)[:, 1]
results["decision_tree"] = {
    "model": dt,
    "metrics": {
        "accuracy": float(accuracy_score(y_test, dt_pred)),
        "precision": float(precision_score(y_test, dt_pred)),
        "recall": float(recall_score(y_test, dt_pred)),
        "roc_auc": float(roc_auc_score(y_test, dt_proba)),
    },
    "type": "sklearn",
    "path": "decision_tree.pkl",
}

# --------------------- Random Forest ---------------------
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_t, y_train)
rf_pred = rf.predict(X_test_t)
rf_proba = rf.predict_proba(X_test_t)[:, 1]
results["random_forest"] = {
    "model": rf,
    "metrics": {
        "accuracy": float(accuracy_score(y_test, rf_pred)),
        "precision": float(precision_score(y_test, rf_pred)),
        "recall": float(recall_score(y_test, rf_pred)),
        "roc_auc": float(roc_auc_score(y_test, rf_proba)),
    },
    "type": "sklearn",
    "path": "random_forest.pkl",
}

# --------------------- Keras Neural Network ---------------------
# Use the same preprocessed arrays. Determine input_dim from X_train_t
input_dim = X_train_t.shape[1]
nn = keras.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

nn.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
nn.fit(X_train_t.toarray() if hasattr(X_train_t, "toarray") else X_train_t,
       y_train, epochs=15, batch_size=32, verbose=0,
       validation_split=0.1)

nn_proba = nn.predict(X_test_t.toarray() if hasattr(X_test_t, "toarray") else X_test_t, verbose=0).ravel()
nn_pred = (nn_proba >= 0.5).astype(int)

results["neural_network"] = {
    "model": nn,
    "metrics": {
        "accuracy": float(accuracy_score(y_test, nn_pred)),
        "precision": float(precision_score(y_test, nn_pred)),
        "recall": float(recall_score(y_test, nn_pred)),
        "roc_auc": float(roc_auc_score(y_test, nn_proba)),
    },
    "type": "keras",
    "path": "neural_network.keras",
}

# --------------------- Save models ---------------------
for key, info in results.items():
    if info["type"] == "keras":
        info["model"].save(MODELS_DIR / info["path"])
    else:
        joblib.dump(info["model"], MODELS_DIR / info["path"])

# --------------------- Pick Best Model ---------------------
# Primary key metric: accuracy (as commonly reported in theses).
# If tie, use roc_auc.
def model_sort_key(item):
    metrics = item[1]["metrics"]
    return (metrics["accuracy"], metrics["roc_auc"])

best_key, best_info = sorted(results.items(), key=model_sort_key, reverse=True)[0]

cfg = {
    "best_model": {
        "name": best_key,
        "type": best_info["type"],
        "path": best_info["path"],
        "metrics": best_info["metrics"],
    }
}
with open(CONFIG_PATH, "w") as f:
    json.dump(cfg, f, indent=2)

# Print a concise report
print("=== Model Evaluation ===")
for k, v in results.items():
    m = v["metrics"]
    print(f"{k:16s}  acc={m['accuracy']:.4f}  prec={m['precision']:.4f}  rec={m['recall']:.4f}  auc={m['roc_auc']:.4f}")
print("\nBest Model:", best_key, best_info["metrics"])
print("Saved preprocess to:", MODELS_DIR / "preprocess.pkl")