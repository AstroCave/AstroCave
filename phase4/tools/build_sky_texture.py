"""Turn NASA SVS Deep Star Maps 2020 (celestial, OpenEXR) into the sky-map textures.

    curl -O https://svs.gsfc.nasa.gov/vis/a000000/a004800/a004851/starmap_2020_8k.exr
    OPENCV_IO_ENABLE_OPENEXR=1 python3 tools/build_sky_texture.py starmap_2020_8k.exr

Needs opencv-python-headless, numpy and Pillow (dev machine only). The map is plate carree with RA 0h at
the centre and RA increasing to the left; that layout is kept (the page's shader expects it).
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "acave_api" / "static" / "sky"


def main(src: str) -> None:
    im = cv2.imread(src, cv2.IMREAD_UNCHANGED)[..., ::-1]  # BGR -> RGB, linear float
    a = 0.012  # asinh softening: keeps the empty sky dark and brings up the Milky Way
    out = np.arcsinh(np.clip(im, 0, None) / a) / np.arcsinh(1.0 / a)
    out = np.clip((out - 0.035) / (1 - 0.035), 0, 1)
    pil = Image.fromarray((out * 255 + 0.5).astype(np.uint8))
    pil.save(OUT / "sky_8k.jpg", "JPEG", quality=88, optimize=True, progressive=True)
    pil.resize((4096, 2048), Image.LANCZOS).save(OUT / "sky_4k.jpg", "JPEG", quality=90, optimize=True,
                                                   progressive=True)


if __name__ == "__main__":
    main(sys.argv[1])
