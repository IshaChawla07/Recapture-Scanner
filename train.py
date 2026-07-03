#!/usr/bin/env python3
"""
train.py (UPGRADED VERSION)
---------------------------
Random Forest classifier for REAL vs SCREEN detection.
Replaces logistic regression with a stronger nonlinear model.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from features import extract_features, FEATURE_NAMES

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(folder):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(files))


def build_dataset(real_dir, screen_dir):
    X, y = [], []

    for p in list_images(real_dir):
        try:
            X.append(extract_features(p))
            y.append(0)
        except Exception as e:
            print(f"[skip] {p}: {e}", file=sys.stderr)

    for p in list_images(screen_dir):
        try:
            X.append(extract_features(p))
            y.append(1)
        except Exception as e:
            print(f"[skip] {p}: {e}", file=sys.stderr)

    return np.array(X), np.array(y)


def evaluate_cv(model, X, y, k=5):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    accs = []
    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        accs.append(accuracy_score(y_test, preds))

    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="real")
    ap.add_argument("--screen", default="screen")
    ap.add_argument("--out", default="model.json")
    args = ap.parse_args()

    print("Loading dataset...")
    X, y = build_dataset(args.real, args.screen)

    print(f"Total samples: {len(y)} | Real: {(y==0).sum()} | Screen: {(y==1).sum()}")

    if len(y) < 20:
        print("Not enough data. Add more images (aim 200+).")
        sys.exit(1)

    # -----------------------------
    # MODEL (Random Forest)
    # -----------------------------
    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # -----------------------------
    # CROSS VALIDATION
    # -----------------------------
    cv_acc = evaluate_cv(model, X, y)
    print(f"\nCV Accuracy: {cv_acc*100:.2f}%")

    # -----------------------------
    # FINAL TRAIN
    # -----------------------------
    model.fit(X, y)

    preds = model.predict(X)

    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds)
    rec = recall_score(y, preds)
    f1 = f1_score(y, preds)

    print("\nTrain Metrics:")
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall   : {rec*100:.2f}%")
    print(f"F1 Score  : {f1:.3f}")

    # -----------------------------
    # FEATURE IMPORTANCE
    # -----------------------------
    print("\nFeature Importance:")
    for name, imp in sorted(zip(FEATURE_NAMES, model.feature_importances_), key=lambda x: -x[1]):
        print(f"{name:25s} {imp:.4f}")

    # -----------------------------
    # SAVE MODEL (JSON + implicit RF)
    # -----------------------------
    import joblib
    joblib.dump(model, "model.pkl")

    model_json = {
        "feature_names": FEATURE_NAMES
    }

    with open(args.out, "w") as f:
        json.dump(model_json, f, indent=2)

    print("\nSaved: model.pkl + model.json")


if __name__ == "__main__":
    main()