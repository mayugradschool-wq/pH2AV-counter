"""Check each nucleus for pH2Av puncta -> POSITIVE cells."""
import numpy as np
from skimage import filters, morphology

from .settings import MIN_PUNCTA


def is_positive(dab_map, nuclei):
    """Return a boolean array: True where a nucleus contains a pH2Av punctum."""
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
