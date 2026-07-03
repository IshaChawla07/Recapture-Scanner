#!/usr/bin/env python3
"""
predict.py
----------
Uses the trained RandomForest model.

Output:
    float in [0,1]
    0 = REAL photo
    1 = SCREEN photo
"""

import argparse
import os
import joblib

from features import extract_features

HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(HERE, "model.pkl")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "model.pkl not found. Run train.py first."
        )
    return joblib.load(MODEL_PATH)


# Load once so we don't reload for every image
_MODEL = load_model()


def score_image(image_path, model_path=None):
    """
    model_path is ignored.
    It is kept only so evaluate.py continues to work unchanged.
    """

    feats = extract_features(image_path)
    feats = feats.reshape(1, -1)

    score = _MODEL.predict_proba(feats)[0][1]

    return float(score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    score = score_image(args.image, args.model)

    print(f"{score:.4f}")


if __name__ == "__main__":
    main()