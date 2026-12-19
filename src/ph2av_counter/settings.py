"""Settings you may tune. Every step of the pipeline reads from here."""
import numpy as np

# --- Nucleus detection -------------------------------------------------------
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
# 0.001 was tuned against hand counts of images 04 and 05.
MIN_SHARPNESS = 0.001

# --- pH2Av call --------------------------------------------------------------
# How strongly a pH2Av punctum must stand out for a nucleus to be positive.
# Raise it to be stricter (fewer positives); lower it to be more lenient.
# 0.089 was tuned against hand counts of images 04 and 05.
MIN_PUNCTA = 0.089

# --- Stain colors ------------------------------------------------------------
# How much red, green, blue light each stain absorbs, measured from our images.
HEMATOXYLIN = np.array([0.19, 0.42, 0.39])  # lavender nuclei
DAB = np.array([0.12, 0.50, 0.30])          # magenta/brown pH2Av
