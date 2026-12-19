"""Convert microscope .tif files to .png copies.

Usage:
    python -m ph2av_counter.convert data/raw data/png
"""
import argparse
from pathlib import Path

from skimage import io


def convert_folder(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for tif in sorted(source.glob("*.tif")):
        image = io.imread(tif)[..., :3]
        png = output / (tif.stem + ".png")
        io.imsave(png, image, check_contrast=False)
        print(png.name, round(png.stat().st_size / 1e6, 1), "MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", nargs="?", default="data/raw",
                        help="folder of .tif files (default: data/raw)")
    parser.add_argument("output", nargs="?", default="data/png",
                        help="where to write .png copies (default: data/png)")
    args = parser.parse_args()
    convert_folder(args.source, args.output)


if __name__ == "__main__":
    main()
