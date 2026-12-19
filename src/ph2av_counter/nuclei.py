"""Find every nucleus -> TOTAL cells."""
import numpy as np
from skimage import feature, filters

from .settings import MAX_SIZE, MIN_CONTRAST, MIN_SHARPNESS, MIN_SIZE, THRESHOLD


def find_nuclei(all_stain):
    """Return an (N, 3) array of (row, column, size) for each nucleus."""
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
