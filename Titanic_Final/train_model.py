"""
Run this script ONCE to train the model and save it.
Usage: python train_model.py
"""

import pandas as pd
import numpy as np
import seaborn as sns
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# ── Load & Clean ──────────────────────────────────────────────────────────────
df = sns.load_dataset("titanic")
df.drop(["deck", "embark_town", "alive", "class", "who", "adult_male"], axis=1, inplace=True)
df["age"].fillna(df["age"].mean(), inplace=True)
df.dropna(subset=["embarked"], inplace=True)

# ── Encode ────────────────────────────────────────────────────────────────────
le = LabelEncoder()
df["sex"]      = le.fit_transform(df["sex"])       # male=1, female=0
df["embarked"] = le.fit_transform(df["embarked"])  # C=0, Q=1, S=2
df = df.astype(int)

# ── Features ──────────────────────────────────────────────────────────────────
X = df.drop("survived", axis=1)
y = df["survived"]

print("Feature columns:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Scale ─────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)       # transform only, not fit!

# ── Train SVM (best cross-val score) ─────────────────────────────────────────
model = SVC(kernel="linear", probability=True)   # probability=True for confidence %
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

# ── Save ──────────────────────────────────────────────────────────────────────
joblib.dump(model,  "model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n✅ Saved: model.pkl and scaler.pkl")
