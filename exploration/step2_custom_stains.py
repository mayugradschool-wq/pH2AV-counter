"""
Step 2: Separate the stains using YOUR image colors, not textbook ones.

Two maps come out:
  - "all stain"  : every nucleus, positive or negative -> later used for TOTAL cells
  - "pH2Av (DAB)": only the magenta/brown signal     -> later used for POSITIVE cells

Colors were measured from your 5 example images:
  - negative nuclei (lavender) absorb green and blue about equally
  - positive puncta (magenta/brown) absorb green much more than blue
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
import numpy as np
import matplotlib.pyplot as plt
from skimage import io

IMAGE_PATH = REPO / "data/png/AB pH2AV 08 100x.png"  # <- change to any of your images

# Your stain colors, as "how much red, green, blue light each stain absorbs"
HEMATOXYLIN = np.array([0.19, 0.42, 0.39])  # lavender nuclei
DAB = np.array([0.12, 0.50, 0.30])          # magenta/brown pH2Av


def to_optical_density(image):
    """Convert brightness to 'how much stain is here'.
    Background (empty glass) becomes 0; darker stain becomes a bigger number."""
    background = np.percentile(image.reshape(-1, 3), 90, axis=0)
    ratio = np.clip((image + 1) / (background + 1), 1e-3, 1)
    return -np.log10(ratio)


def separate(image):
    od = to_optical_density(image.astype(float))
    h = HEMATOXYLIN / np.linalg.norm(HEMATOXYLIN)
    d = DAB / np.linalg.norm(DAB)
    leftover = np.cross(h, d)
    unmix = np.linalg.inv(np.array([h, d, leftover]))
    amounts = od.reshape(-1, 3) @ unmix
    dab_map = amounts[:, 1].reshape(image.shape[:2]).clip(min=0)
    all_stain = od.sum(axis=2)  # every nucleus, whatever its color
    return all_stain, dab_map


image = io.imread(IMAGE_PATH)[..., :3]
all_stain, dab_map = separate(image)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].imshow(image)
axes[0].set_title("Original")
axes[1].imshow(all_stain, cmap="gray_r", vmax=np.percentile(all_stain, 99.5))
axes[1].set_title("All stain (all nuclei)")
axes[2].imshow(dab_map, cmap="gray_r", vmax=np.percentile(dab_map, 99.9))
axes[2].set_title("pH2Av (DAB)")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
