"""Generate the minimal white-and-black DataAgent mark for Windows and the UI.

Usage: uv run python scripts/make_icon.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "desktop" / "build"
ASSETS = ROOT / "desktop" / "src" / "renderer" / "src" / "assets"


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)

    size = 1024
    image = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    inset = 190
    draw.ellipse(
        (inset, inset, size - inset, size - inset),
        outline=(0, 0, 0, 255),
        width=72,
    )

    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    image.save(BUILD / "icon.ico", format="ICO", sizes=ico_sizes)
    image.save(BUILD / "icon-dog.ico", format="ICO", sizes=ico_sizes)
    image.resize((512, 512), Image.Resampling.LANCZOS).save(BUILD / "icon.png", format="PNG")
    image.resize((256, 256), Image.Resampling.LANCZOS).save(ASSETS / "app-mark.png", format="PNG")

    print(f"wrote {BUILD / 'icon.ico'}")
    print(f"wrote {BUILD / 'icon-dog.ico'} (legacy shortcut)")
    print(f"wrote {BUILD / 'icon.png'}")
    print(f"wrote {ASSETS / 'app-mark.png'}")


if __name__ == "__main__":
    main()
