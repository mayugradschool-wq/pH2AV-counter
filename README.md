# pH2AV-counter

Automated counting of **pH2Av-positive Kenyon cell nuclei** in brightfield IHC images
(100x). For each image it finds every nucleus (total cells), checks each one for
pH2Av puncta (positive cells), and reports the percent positive, plus a check image
so you can verify every call by eye.

![example check image: magenta = positive, cyan = negative](docs/example_check.png)

## How it works

1. **Stain separation** (`stains.py`): converts the RGB image to optical density and
   unmixes it using stain colors measured from our own images:
   - *all stain*: every nucleus, positive or negative (lavender hematoxylin)
   - *DAB map*: only the magenta/brown pH2Av signal
2. **Nucleus detection** (`nuclei.py`): removes large-scale shading, finds round blobs
   in the nucleus size range (Laplacian-of-Gaussian), then drops low-contrast specks
   and blurry, out-of-focus nuclei.
3. **pH2Av call** (`puncta.py`): a white top-hat filter on the DAB map keeps only
   small, punctate spots; a nucleus is positive if its strongest punctum passes
   `MIN_PUNCTA`.
4. **Output** (`pipeline.py`): a CSV of counts and one check image per input.

Thresholds were tuned against hand counts of images 04 and 05.

## Repository layout

```
pH2AV-counter/
├── src/ph2av_counter/      # the package
│   ├── settings.py         # all tunable thresholds and stain colors
│   ├── stains.py           # stain separation
│   ├── nuclei.py           # nucleus detection
│   ├── puncta.py           # pH2Av positive/negative call
│   ├── pipeline.py         # run on a folder -> CSV + check images
│   └── convert.py          # .tif -> .png conversion
├── exploration/            # step-by-step scripts used to develop the method
├── data/
│   ├── raw/                # original microscope .tif files
│   └── png/                # .png copies used for analysis
├── tests/                  # quick checks on a synthetic image
├── docs/                   # images used in this README
├── results/                # outputs (not tracked by git)
├── pyproject.toml
└── requirements.txt
```

## Setup

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .            # or: pip install -e ".[dev]" to also get pytest
```

## Usage

Count every image in `data/png` and write results to `results/`:

```bash
ph2av-counter                         # same as: ph2av-counter data/png --out results
ph2av-counter path/to/images --out path/to/results
```

This produces:

- `results/pH2Av_counts.csv` with columns `image, positive_cells, total_cells, percent_positive`
- `results/check images/<image>_check.png`: magenta circles = positive, cyan = negative

Convert new microscope `.tif` files to `.png` first, if needed:

```bash
ph2av-convert data/raw data/png
```

You can also run either without installing the commands: `python -m ph2av_counter`
(from `src/`) or `python -m ph2av_counter.convert`.

From Python:

```python
from ph2av_counter import analyze
positive, total, percent = analyze("data/png/AB pH2AV 05 100x.png", check_folder="results")
```

## Tuning

All thresholds live in [`src/ph2av_counter/settings.py`](src/ph2av_counter/settings.py),
each with a comment on what raising or lowering it does. After changing one, rerun
and look at the check images.

| Setting | What it controls |
|---|---|
| `MIN_SIZE`, `MAX_SIZE` | nucleus size range (nuclei are ~35–45 px across at 100x) |
| `THRESHOLD` | how dark a blob must be to count as a nucleus |
| `MIN_CONTRAST` | rejects specks in empty neuropil or on the glass |
| `MIN_SHARPNESS` | rejects blurry, out-of-focus nuclei |
| `MIN_PUNCTA` | how strong a punctum must be to call a nucleus positive |
| `HEMATOXYLIN`, `DAB` | stain color vectors used for unmixing |

If you image at a different magnification or with a different stain batch, re-check
the size range and stain colors first.

## Exploration scripts

`exploration/step1` to `step4` are the standalone scripts used to build the method one
step at a time (split stains → custom stain colors → find nuclei → call positives).
Each opens one image and shows or saves a picture, which is handy for tuning on a single
image:

```bash
python exploration/step4_positive_cells.py
```

## Tests

```bash
pytest
```
