"""Make degraded copies of a sample of the dataset images, as a stand-in for real-world scans.

    uv run python data/degrade.py        (also run by `uv run python tasks.py download`)

No real-world scanned invoices were available for this project (the MIDD scans are not in its
Zenodo record). So we simulate a cheap office scanner: each sampled clean image gets a mild
Gaussian blur, a 1-3 degree skew, sensor noise, a downscale to about 150 dpi, and heavy JPEG
compression. Phase 4b reports OCR accuracy on the clean and degraded copies as separate rows, so
the cost of bad scan quality is visible instead of hidden.

Deterministic: a fixed seed picks the images and each image's parameters. Every parameter is
recorded in data/raw/degraded/MANIFEST.json next to the original path, so the original's
annotations remain the ground truth for its degraded copy.
"""

import io
import json
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
OUT_DIR = RAW_DIR / "degraded"
SEED = 20261204
PER_SOURCE = 30
TARGET_DPI = 150
PAGE_WIDTH_INCHES = 8.5  # assume US Letter width when converting pixels to dpi

SOURCES = {
    "fatura": RAW_DIR / "fatura" / "invoices_dataset_final" / "images",
    "invoice_images_ocr": RAW_DIR / "invoice_images_ocr" / "images",
}


@dataclass(frozen=True)
class Degradation:
    blur_radius: float  # Gaussian blur, pixels
    rotation_deg: float  # skew, +/- 1..3 degrees
    noise_sigma: float  # Gaussian sensor noise, grey levels
    target_dpi: int  # downscale so the page width is PAGE_WIDTH_INCHES at this dpi
    jpeg_quality: int  # lower = stronger block artifacts


def sample_params(rng: random.Random) -> Degradation:
    return Degradation(
        blur_radius=round(rng.uniform(0.6, 1.4), 2),
        rotation_deg=round(rng.uniform(1.0, 3.0) * rng.choice([-1, 1]), 2),
        noise_sigma=round(rng.uniform(8.0, 18.0), 1),
        target_dpi=TARGET_DPI,
        jpeg_quality=rng.randint(30, 55),
    )


def degrade(image: Image.Image, params: Degradation, noise_seed: int) -> bytes:
    """Apply the degradations in the order a scanner would introduce them; return JPEG bytes."""
    img = image.convert("L")  # office scans are usually greyscale

    # 1. The page is fed slightly crooked. White fill, like the scanner lid.
    img = img.rotate(
        params.rotation_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255
    )
    # 2. Optics are not perfectly focused.
    img = img.filter(ImageFilter.GaussianBlur(params.blur_radius))
    # 3. Downscale to roughly the target dpi (never upscale).
    target_width = int(PAGE_WIDTH_INCHES * params.target_dpi)
    if img.width > target_width:
        height = round(img.height * target_width / img.width)
        img = img.resize((target_width, height), Image.Resampling.LANCZOS)
    # 4. Sensor noise: zero-mean Gaussian, from a seeded generator so it is repeatable.
    pixels = np.asarray(img, dtype=np.float32)
    pixels += np.random.default_rng(noise_seed).normal(0.0, params.noise_sigma, pixels.shape)
    img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
    # 5. Saved as a low-quality JPEG: block artifacts around the text.
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=params.jpeg_quality)
    return out.getvalue()


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    rng = random.Random(SEED)
    manifest: list[dict[str, object]] = []
    for source, folder in SOURCES.items():
        images = sorted(folder.glob("*.jpg")) if folder.exists() else []
        if not images:
            print(f"[skip] {source}: no images in {folder} (run data/download.py first)")
            continue
        (OUT_DIR / source).mkdir(parents=True)
        for i, original in enumerate(rng.sample(images, min(PER_SOURCE, len(images)))):
            params = sample_params(rng)
            with Image.open(original) as image:
                data = degrade(image, params, noise_seed=SEED + i)
            out = OUT_DIR / source / original.name
            out.write_bytes(data)
            manifest.append(
                {
                    "source": source,
                    "degraded": out.relative_to(RAW_DIR).as_posix(),
                    "original": original.relative_to(RAW_DIR).as_posix(),
                    **asdict(params),
                }
            )
        print(f"[ok]   {source}: {sum(m['source'] == source for m in manifest)} degraded copies")
    if manifest:
        (OUT_DIR / "MANIFEST.json").write_text(
            json.dumps(
                {
                    "purpose": "Stand-in for real-world scans, which were not available.",
                    "seed": SEED,
                    "images": manifest,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
