import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save check images without opening windows
import matplotlib.pyplot as plt
import numpy as np
from skimage import io, filters, feature, morphology

IMAGE_FOLDER = "/Users/mayukhabommaraju/Desktop/pH2AV project/AB exp pH2AV images"

# --- Settings you may tune ---------------------------------------------------
# Blob size, in pixels. A nucleus here is ~35-45 px across at 100x.
MIN_SIZE = 8    # smallest blob "radius" to look for (roughly radius / 1.4)
MAX_SIZE = 16   # largest
# How dark a blob must be to count. Lower = finds fainter nuclei (and more junk).
THRESHOLD = 0.004
# How much darker than its surroundings a nucleus center must be.
# Raise it if circles appear in empty areas; lower it if faint nuclei are missed.
MIN_CONTRAST = 0.02
# How in-focus a nucleus must be to count. Raise it to be stricter
# (fewer, only crisp nuclei); lower it to include blurrier ones.
# 0.001 was tuned against your hand counts of images 4 and 5.
MIN_SHARPNESS = 0.001
# How strongly a pH2Av punctum must stand out for a nucleus to be positive.
# Raise it to be stricter (fewer positives); lower it to be more lenient.
# 0.089 was tuned against hand counts of images 04 and 05.
MIN_PUNCTA = 0.089

# --- Stain separation (same as step 2) --------------------------------------
HEMATOXYLIN = np.array([0.19, 0.42, 0.39])  # lavender nuclei
DAB = np.array([0.12, 0.50, 0.30])          # magenta/brown pH2Av


def to_optical_density(image):
    background = np.percentile(image.reshape(-1, 3), 90, axis=0)
    ratio = np.clip((image + 1) / (background + 1), 1e-3, 1)
    return -np.log10(ratio)


def separate(image):
    od = to_optical_density(image.astype(float))
    h = HEMATOXYLIN / np.linalg.norm(HEMATOXYLIN)
    d = DAB / np.linalg.norm(DAB)
    unmix = np.linalg.inv(np.array([h, d, np.cross(h, d)]))
    amounts = od.reshape(-1, 3) @ unmix
    dab_map = amounts[:, 1].reshape(image.shape[:2]).clip(min=0)
    all_stain = od.sum(axis=2)
    return all_stain, dab_map


# --- Find nuclei -------------------------------------------------------------
def find_nuclei(all_stain):
    # Remove slow, large-scale shading (e.g. the pale neuropil in the middle)
    # so only small, local dark spots stand out.
    local = all_stain - filters.gaussian(all_stain, 60)
    # Look for round blobs in the nucleus size range.
    # Each result is (row, column, size).
    blobs = feature.blob_log(local.clip(min=0), min_sigma=MIN_SIZE,
                             max_sigma=MAX_SIZE, num_sigma=5,
                             threshold=THRESHOLD, overlap=0.3)
    # Drop blobs whose center is barely darker than its surroundings.
    # These are specks in empty neuropil or on the glass, not nuclei.
    smooth = filters.gaussian(local, 3)
    keep = [smooth[int(r), int(c)] > MIN_CONTRAST for r, c, s in blobs]
    blobs = blobs[keep]

    # Drop blurry, out-of-focus nuclei, like you do by eye.
    # "Sharpness" = how abruptly the stain changes at the nucleus edge.
    # A sharp nucleus has a crisp edge (big change); a blurry one fades out.
    edge_strength = filters.gaussian(
        np.abs(filters.laplace(filters.gaussian(all_stain, 2))), 4)
    sharp = []
    for r, c, s in blobs:
        r, c, radius = int(r), int(c), int(s * 1.41)
        patch = edge_strength[max(r - radius, 0):r + radius + 1,
                              max(c - radius, 0):c + radius + 1]
        sharp.append(patch.max() > MIN_SHARPNESS)
    return blobs[sharp]



# --- Check each nucleus for pH2Av ---------------------------------------------
def is_positive(dab_map, nuclei):
    # "Top-hat" keeps only small spots that are darker than their immediate
    # surroundings, i.e. puncta. Broad haze and diffuse background drop out.
    smooth = filters.gaussian(dab_map, 1)
    puncta = morphology.white_tophat(smooth, morphology.disk(6))
    rows, cols = np.mgrid[:dab_map.shape[0], :dab_map.shape[1]]
    positive = []
    for r, c, s in nuclei:
        radius = s * 1.41
        r0, c0, box = int(r), int(c), int(radius) + 1
        window = (slice(max(r0 - box, 0), r0 + box + 1),
                  slice(max(c0 - box, 0), c0 + box + 1))
        # Pixels inside this nucleus's circle
        inside = (rows[window] - r) ** 2 + (cols[window] - c) ** 2 <= radius ** 2
        positive.append(puncta[window][inside].max() > MIN_PUNCTA)
    return np.array(positive, dtype=bool)


# --- Run on one image --------------------------------------------------------
def analyze(image_path, check_folder):
    image = io.imread(image_path)[..., :3]
    all_stain, dab_map = separate(image)
    nuclei = find_nuclei(all_stain)
    positive = is_positive(dab_map, nuclei)

    total = len(nuclei)
    n_pos = int(positive.sum())
    percent = 100 * n_pos / total if total else 0

    # Check image: magenta = positive, cyan = negative
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(image)
    for (row, col, size), pos in zip(nuclei, positive):
        ax.add_patch(plt.Circle((col, row), size * 1.41, fill=False,
                                color="magenta" if pos else "cyan",
                                linewidth=1.5 if pos else 0.8))
    ax.set_title(f"{image_path.name}: {n_pos} positive / {total} total "
                 f"({percent:.1f}%)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(check_folder / f"{image_path.stem}_check.png", dpi=150)
    plt.close(fig)

    return n_pos, total, percent


# --- Run on the whole folder -------------------------------------------------
def main():
    folder = Path(IMAGE_FOLDER)
    results_folder = folder / "results"
    check_folder = results_folder / "check images"
    check_folder.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in (".tif", ".tiff", ".png"))
    if not images:
        print("No .tif or .png images found in", folder)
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


if __name__ == "__main__":
    main()
