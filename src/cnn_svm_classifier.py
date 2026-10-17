
from pathlib import Path
import time
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "lfw_embeddings.npz"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load CNN embeddings
data = np.load(DATA_PATH, allow_pickle=True)
X = data["embeddings"]
y = data["labels"]

# Reproduce the original 75/25 split using the same seed
indices = np.arange(len(y))
train_idx, test_idx = train_test_split(
    indices,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# Fit preprocessing only on training data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training samples:", len(y_train))
print("Testing samples:", len(y_test))
print("CNN features:", X_train.shape[1])

# Train SVM
model = SVC(kernel="rbf", C=1.0, random_state=42)

start = time.time()
model.fit(X_train, y_train)
training_time = time.time() - start

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

print("\n--- CNN EMBEDDINGS + SVM ---")
print(f"Accuracy:        {accuracy:.4f}")
print(f"Macro precision: {precision:.4f}")
print(f"Macro recall:    {recall:.4f}")
print(f"Macro F1:        {f1:.4f}")
print(f"Training time:   {training_time:.2f} seconds")

print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Save model and its scaler
joblib.dump(
    {"scaler": scaler, "model": model},
    MODEL_DIR / "cnn_svm_model.joblib",
)

np.savez_compressed(
    RESULTS_DIR / "cnn_svm_results.npz",
    train_indices=train_idx,
    test_indices=test_idx,
    y_true=y_test,
    y_pred=y_pred,
    accuracy=accuracy,
    precision=precision,
    recall=recall,
    f1=f1,
    training_time=training_time,
)

print("\nSaved model: models/cnn_svm_model.joblib")
print("Saved results: results/cnn_svm_results.npz")
