"""Quick checks on a small synthetic image (no real data needed)."""
import numpy as np

from ph2av_counter import find_nuclei, is_positive, separate


def make_image():
    """Pale background with two lavender nuclei; the right one has a dark punctum."""
    image = np.full((200, 300, 3), 235, dtype=np.uint8)
    rows, cols = np.mgrid[:200, :300]
    lavender = np.array([150, 90, 160], dtype=np.uint8)
    for c in (90, 210):
        disk = (rows - 100) ** 2 + (cols - c) ** 2 <= 18 ** 2
        image[disk] = lavender
    punctum = (rows - 100) ** 2 + (cols - 210) ** 2 <= 3 ** 2
    image[punctum] = [110, 20, 70]  # magenta/brown pH2Av
    return image


def test_separate_shapes():
    image = make_image()
    all_stain, dab_map = separate(image)
    assert all_stain.shape == dab_map.shape == image.shape[:2]
    assert (dab_map >= 0).all()


def test_finds_nuclei_and_positive():
    all_stain, dab_map = separate(make_image())
    nuclei = find_nuclei(all_stain)
    assert len(nuclei) == 2
    positive = is_positive(dab_map, nuclei)
    # Sort by column so left nucleus comes first
    order = np.argsort(nuclei[:, 1])
    assert positive[order].tolist() == [False, True]
