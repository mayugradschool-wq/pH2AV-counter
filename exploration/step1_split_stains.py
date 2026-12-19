"""
Step 1: Open one IHC image and separate the two stains.

Hematoxylin (blue) marks every nucleus -> later used for TOTAL cells.
DAB (brown) marks pH2Av             -> later used for POSITIVE cells.

Setup (once, in your terminal):
    pip install scikit-image matplotlib
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
import matplotlib.pyplot as plt
from skimage import io
from skimage.color import rgb2hed

IMAGE_PATH = REPO / "data/raw/AB pH2AV 08 100x.tif"  # <- change this to one of your image files

# Load the image
image = io.imread(IMAGE_PATH)
print("Image shape:", image.shape)  # expect (height, width, 3)

# Some cameras save a 4th "transparency" channel; drop it if present
if image.shape[-1] == 4:
    image = image[..., :3]

# Color deconvolution: split the RGB image into stain amounts
# rgb2hed returns 3 layers: Hematoxylin, Eosin, DAB (we ignore Eosin)
hed = rgb2hed(image)
hematoxylin = hed[..., 0]
dab = hed[..., 2]

# Show the original next to each separated stain
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(image)
axes[0].set_title("Original")
axes[1].imshow(hematoxylin, cmap="Blues")
axes[1].set_title("Hematoxylin (all nuclei)")
axes[2].imshow(dab, cmap="Oranges")
axes[2].set_title("DAB (pH2Av)")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
