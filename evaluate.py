#!/usr/bin/env python3
"""
evaluate.py
-----------
Measure the TRUE accuracy of a trained model on a held-out test set -
photos the model has never seen during training or cross-validation.

This is different from the cross-validation number train.py prints:
that number is estimated by rotating through slices of your TRAINING
data. This script requires a completely separate batch of photos you
set aside beforehand, which is the only honest way to know if you're
above the 95% bar on genuinely new photos.

Usage:
    python evaluate.py --real test_real/ --screen test_screen/ --model model.json

Prints:
    - overall accuracy
    - confusion matrix (real vs screen)
    - precision / recall for the "screen" class
    - list of every misclassified file with its score, so you can
      inspect what's going wrong
"""

import argparse
import glob
import os
import sys

import numpy as np

from predict import score_image
from train import list_images  # reuse the same file-listing logic


def evaluate(real_dir, screen_dir, model_path):
    rows = []  # (path, true_label, score)
    for p in list_images(real_dir):
        try:
            rows.append((p, 0, score_image(p, model_path)))
        except Exception as e:
            print(f"  [skip] {p}: {e}", file=sys.stderr)
    for p in list_images(screen_dir):
        try:
            rows.append((p, 1, score_image(p, model_path)))
        except Exception as e:
            print(f"  [skip] {p}: {e}", file=sys.stderr)

    if not rows:
        print("No images found. Check --real/--screen paths.", file=sys.stderr)
        sys.exit(1)

    n_real = sum(1 for _, y, _ in rows if y == 0)
    n_screen = sum(1 for _, y, _ in rows if y == 1)
    print(f"Evaluating on {n_real} real photos, {n_screen} screen photos "
          f"({os.path.abspath(real_dir)}, {os.path.abspath(screen_dir)})")
    print(f"Model: {model_path if os.path.exists(model_path) else '(none found - using fallback heuristic)'}\n")

    tp = fp = tn = fn = 0
    misclassified = []
    for path, y_true, score in rows:
        y_pred = 1 if score >= 0.5 else 0
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
        elif y_true == 1 and y_pred == 0:
            fn += 1
        if y_pred != y_true:
            misclassified.append((path, y_true, score))

    total = len(rows)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else float("nan")

    print(f"Accuracy:  {accuracy*100:.1f}%  ({tp+tn}/{total} correct)")
    print(f"Precision (screen): {precision*100:.1f}%   Recall (screen): {recall*100:.1f}%   F1: {f1:.3f}\n")

    print("Confusion matrix:")
    print(f"                 predicted real   predicted screen")
    print(f"  actual real         {tn:>5}             {fp:>5}")
    print(f"  actual screen       {fn:>5}             {tp:>5}")

    if misclassified:
        print(f"\nMisclassified ({len(misclassified)}):")
        for path, y_true, score in sorted(misclassified, key=lambda r: r[2]):
            true_label = "real" if y_true == 0 else "screen"
            print(f"  score={score:.4f}  true={true_label:6s}  {path}")
    else:
        print("\nNo misclassifications on this test set.")

    if accuracy >= 0.95:
        print(f"\n>= 95% target met on this held-out set.")
    else:
        print(f"\nBelow the 95% target. See misclassified list above, or add more/varied training data.")

    return accuracy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="folder of held-out REAL photos (not used in training)")
    ap.add_argument("--screen", required=True, help="folder of held-out SCREEN photos (not used in training)")
    ap.add_argument("--model", default="model.json")
    args = ap.parse_args()
    evaluate(args.real, args.screen, args.model)


if __name__ == "__main__":
    main()
