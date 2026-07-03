import time
import glob
import os
import statistics
from predict import score_image


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_IMAGE_DIR = os.path.join(BASE_DIR, "data", "test", "real")


def list_images(folder):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return files


def measure_latency(image_path, runs=10):
    for _ in range(3):
        score_image(image_path)

    times = []

    for _ in range(runs):
        start = time.perf_counter()
        score_image(image_path)
        end = time.perf_counter()
        times.append((end - start) * 1000)

    return sum(times) / len(times)


def main():
    print("Current dir:", os.getcwd())
    print("Testing folder:", TEST_IMAGE_DIR)

    images = list_images(TEST_IMAGE_DIR)

    print("Found images:", len(images))

    if len(images) == 0:
        print("ERROR: No images found. Fix dataset path.")
        return

    latencies = []

    for img in images[:20]:
        print("Processing:", img)
        t = measure_latency(img)
        latencies.append(t)
        print(f"{os.path.basename(img)} -> {t:.2f} ms")

    print("\n====================")
    print("Average latency:", sum(latencies)/len(latencies), "ms")
    print("====================")


if __name__ == "__main__":
    main()