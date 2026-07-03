#!/usr/bin/env python3
"""
split_dataset.py
-----------------
Randomly splits your full photo collection into a training set and a
held-out test set - done in code, so there's no manual copying/sorting
and the split is reproducible (fixed seed).

Usage:
    python split_dataset.py --real all_real/ --screen all_screen/ \\
        --test_ratio 0.2 --out_dir data --seed 42

Input:
    all_real/    - every real photo you took
    all_screen/  - every screen/printout photo you took

Output (copies files, originals untouched):
    data/train/real/
    data/train/screen/
    data/test/real/
    data/test/screen/

Then:
    python train.py    --real data/train/real --screen data/train/screen --out model.json
    python evaluate.py --real data/test/real  --screen data/test/screen  --model model.json
"""

import argparse
import os
import random
import shutil
import sys

from train import list_images, IMG_EXTS  # reuse the same image-listing logic


def split_one_class(files, test_ratio, rng):
    """Pure ratio-based split: round(n * test_ratio), regardless of n.
    Guarantees at least 1 photo on each side whenever n >= 2, so it
    behaves sensibly for small collections (e.g. 10 photos) and large
    ones (e.g. 500 photos) alike, without any hidden minimum-count cutoff."""
    files = list(files)
    rng.shuffle(files)
    n = len(files)
    if n == 0:
        return [], []
    if n == 1:
        return files, []  # nothing to hold out, keep the single photo for training

    n_test = round(n * test_ratio)
    n_test = max(1, n_test)          # always hold out at least 1 if we have >= 2
    n_test = min(n_test, n - 1)      # always keep at least 1 for training

    test_files = files[:n_test]
    train_files = files[n_test:]
    return train_files, test_files


def copy_files(files, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    for src in files:
        dst = os.path.join(dest_dir, os.path.basename(src))
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="folder containing ALL your real photos")
    ap.add_argument("--screen", required=True, help="folder containing ALL your screen photos")
    ap.add_argument("--test_ratio", type=float, default=0.2, help="fraction held out for testing (default 0.2)")
    ap.add_argument("--out_dir", default="data", help="where to write train/ and test/ subfolders")
    ap.add_argument("--seed", type=int, default=42, help="random seed, for a reproducible split")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    real_files = list_images(args.real)
    screen_files = list_images(args.screen)

    if len(real_files) < 2 or len(screen_files) < 2:
        print("Need at least 2 photos per class to make a train/test split (aim for 50+ for a good model).", file=sys.stderr)
        print(f"\nSupported extensions: {IMG_EXTS}", file=sys.stderr)
        for label, folder, found in (("--real", args.real, real_files), ("--screen", args.screen, screen_files)):
            abspath = os.path.abspath(folder)
            exists = os.path.isdir(folder)
            print(f"\n{label} = '{folder}'  (resolved to: {abspath})", file=sys.stderr)
            print(f"  folder exists: {exists}", file=sys.stderr)
            if exists:
                all_entries = os.listdir(folder)
                print(f"  total entries in folder: {len(all_entries)}", file=sys.stderr)
                print(f"  first 10 entries: {all_entries[:10]}", file=sys.stderr)
                print(f"  matched as images: {len(found)}", file=sys.stderr)
            else:
                print(f"  -> this path does not exist from your current directory. Check for typos "
                      f"or run this from the folder containing '{folder}'.", file=sys.stderr)
        sys.exit(1)

    real_train, real_test = split_one_class(real_files, args.test_ratio, rng)
    screen_train, screen_test = split_one_class(screen_files, args.test_ratio, rng)

    train_real_dir = os.path.join(args.out_dir, "train", "real")
    train_screen_dir = os.path.join(args.out_dir, "train", "screen")
    test_real_dir = os.path.join(args.out_dir, "test", "real")
    test_screen_dir = os.path.join(args.out_dir, "test", "screen")

    copy_files(real_train, train_real_dir)
    copy_files(screen_train, train_screen_dir)
    copy_files(real_test, test_real_dir)
    copy_files(screen_test, test_screen_dir)

    print(f"Real:   {len(real_files)} total -> {len(real_train)} train / {len(real_test)} test")
    print(f"Screen: {len(screen_files)} total -> {len(screen_train)} train / {len(screen_test)} test")
    print(f"\nWrote:")
    print(f"  {train_real_dir}")
    print(f"  {train_screen_dir}")
    print(f"  {test_real_dir}")
    print(f"  {test_screen_dir}")
    print(f"\nNext:")
    print(f"  python train.py    --real {train_real_dir} --screen {train_screen_dir} --out model.json")
    print(f"  python evaluate.py --real {test_real_dir}  --screen {test_screen_dir}  --model model.json")


if __name__ == "__main__":
    main()