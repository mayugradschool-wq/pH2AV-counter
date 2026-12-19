"""Run the full count on a folder of images and write a CSV + check images.

Usage:
    python -m ph2av_counter data/png --out results
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save check images without opening windows
import matplotlib.pyplot as plt
from skimage import io

from .nuclei import find_nuclei
from .puncta import is_positive
from .stains import separate

IMAGE_SUFFIXES = (".tif", ".tiff", ".png")


def analyze(image_path, check_folder=None):
    """Count one image. Returns (positive, total, percent).

    If check_folder is given, saves a check image there:
    magenta circle = positive, cyan circle = negative.
    """
    image_path = Path(image_path)
    image = io.imread(image_path)[..., :3]
    all_stain, dab_map = separate(image)
    nuclei = find_nuclei(all_stain)
    positive = is_positive(dab_map, nuclei)

    total = len(nuclei)
    n_pos = int(positive.sum())
    percent = 100 * n_pos / total if total else 0

    if check_folder is not None:
        save_check_image(image, nuclei, positive, image_path.name,
                         Path(check_folder) / f"{image_path.stem}_check.png",
                         title=f"{n_pos} positive / {total} total ({percent:.1f}%)")

    return n_pos, total, percent


def save_check_image(image, nuclei, positive, name, out_path, title=""):
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(image)
    for (row, col, size), pos in zip(nuclei, positive):
        ax.add_patch(plt.Circle((col, row), size * 1.41, fill=False,
                                color="magenta" if pos else "cyan",
                                linewidth=1.5 if pos else 0.8))
    ax.set_title(f"{name}: {title}")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_folder(image_folder, results_folder):
    image_folder, results_folder = Path(image_folder), Path(results_folder)
    check_folder = results_folder / "check images"
    check_folder.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in image_folder.iterdir()
                    if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        print("No .tif or .png images found in", image_folder)
        return

    csv_path = results_folder / "pH2Av_counts.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "positive_cells", "total_cells",
                         "percent_positive"])
        for image_path in images:
            n_pos, total, percent = analyze(image_path, check_folder)
            writer.writerow([image_path.stem, n_pos, total, round(percent, 1)])
            print(f"{image_path.name}: {n_pos} / {total} = {percent:.1f}%")

    print("\nSaved CSV:", csv_path)
    print("Saved check images in:", check_folder)


def main():
    parser = argparse.ArgumentParser(
        description="Count pH2Av-positive nuclei in a folder of IHC images.")
    parser.add_argument("images", nargs="?", default="data/png",
                        help="folder of .png/.tif images (default: data/png)")
    parser.add_argument("--out", default="results",
                        help="where to save the CSV and check images "
                             "(default: results)")
    args = parser.parse_args()
    run_folder(args.images, args.out)


if __name__ == "__main__":
    main()
