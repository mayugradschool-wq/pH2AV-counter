"""Separate an RGB IHC image into an "all stain" map and a pH2Av (DAB) map."""
import numpy as np

from .settings import DAB, HEMATOXYLIN


def to_optical_density(image):
    """Convert brightness to 'how much stain is here'.
    Background (empty glass) becomes 0; darker stain becomes a bigger number."""
    background = np.percentile(image.reshape(-1, 3), 90, axis=0)
    ratio = np.clip((image + 1) / (background + 1), 1e-3, 1)
    return -np.log10(ratio)


def separate(image):
    """Return (all_stain, dab_map) for an RGB image."""
    od = to_optical_density(image.astype(float))
    h = HEMATOXYLIN / np.linalg.norm(HEMATOXYLIN)
    d = DAB / np.linalg.norm(DAB)
    unmix = np.linalg.inv(np.array([h, d, np.cross(h, d)]))
    amounts = od.reshape(-1, 3) @ unmix
    dab_map = amounts[:, 1].reshape(image.shape[:2]).clip(min=0)
    all_stain = od.sum(axis=2)  # every nucleus, whatever its color
    return all_stain, dab_map
