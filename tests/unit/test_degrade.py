import io
import random

from PIL import Image, ImageDraw

from data.degrade import PAGE_WIDTH_INCHES, Degradation, degrade, sample_params


def page(width: int = 2550, height: int = 3300) -> Image.Image:
    """A 300 dpi US Letter page with some black text-like bars."""
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    for y in range(200, 3000, 120):
        draw.rectangle((200, y, 2300, y + 40), fill="black")
    return img


def test_params_stay_in_the_documented_ranges() -> None:
    rng = random.Random(1)
    for _ in range(200):
        p = sample_params(rng)
        assert 0.6 <= p.blur_radius <= 1.4
        assert 1.0 <= abs(p.rotation_deg) <= 3.0
        assert 8.0 <= p.noise_sigma <= 18.0
        assert 30 <= p.jpeg_quality <= 55
        assert p.target_dpi == 150


def test_same_seed_same_bytes() -> None:
    params = sample_params(random.Random(7))
    assert degrade(page(), params, noise_seed=3) == degrade(page(), params, noise_seed=3)
    assert degrade(page(), params, noise_seed=3) != degrade(page(), params, noise_seed=4)


def test_output_is_a_greyscale_jpeg_at_about_150_dpi() -> None:
    params = Degradation(1.0, 2.0, 12.0, 150, 40)
    out = Image.open(io.BytesIO(degrade(page(), params, noise_seed=1)))
    assert out.format == "JPEG"
    assert out.mode == "L"
    assert out.width == int(PAGE_WIDTH_INCHES * 150)


def test_small_images_are_not_upscaled() -> None:
    params = Degradation(1.0, 1.0, 10.0, 150, 40)
    out = Image.open(io.BytesIO(degrade(page(800, 1000), params, noise_seed=1)))
    assert out.width < int(PAGE_WIDTH_INCHES * 150)


def test_degradation_actually_changes_pixels() -> None:
    original = page().convert("L").resize((1275, 1650))
    params = Degradation(1.2, 2.5, 15.0, 150, 35)
    degraded = Image.open(io.BytesIO(degrade(page(), params, noise_seed=1))).resize((1275, 1650))
    differing = sum(a != b for a, b in zip(original.tobytes(), degraded.tobytes(), strict=True))
    assert differing > 0.3 * 1275 * 1650
