"""Generate a 100% synthetic 4x4 gridded shelf test PNG for vision testing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def create_synthetic_shelf_png(out_path: Path) -> Path:
    width, height = 800, 600
    img = Image.new("RGB", (width, height), color=(244, 246, 248))
    draw = ImageDraw.Draw(img)

    # Shelf horizontal planks
    for y in (200, 420):
        draw.rectangle([30, y, 770, y + 14], fill=(165, 130, 95))

    # Synthetic item 1: blue toolbox/drill case on top-left (cells A1-B2)
    draw.rectangle([70, 85, 290, 198], fill=(37, 99, 235), outline=(20, 40, 110), width=3)
    draw.text((88, 130), "ACME 18V DRILL", fill=(255, 255, 255))

    # Synthetic item 2: red first aid kit on top-right (cells C1-D2)
    draw.rectangle([455, 95, 690, 198], fill=(220, 38, 38), outline=(120, 20, 20), width=3)
    draw.text((485, 136), "FIRST AID KIT", fill=(255, 255, 255))

    # Synthetic item 3: yellow battery box on lower shelf (cells B3-C3)
    draw.rectangle([235, 295, 455, 418], fill=(234, 179, 8), outline=(133, 77, 14), width=3)
    draw.text((262, 346), "AA BATTERIES x24", fill=(20, 20, 20))

    # Set-of-Mark 4x4 grid (A-D x 1-4) matching LociVision prompt contract
    cols = ("A", "B", "C", "D")
    cw, ch = width // 4, height // 4
    for c in range(1, 4):
        draw.line([(c * cw, 0), (c * cw, height)], fill=(148, 163, 184), width=2)
    for r in range(1, 4):
        draw.line([(0, r * ch), (width, r * ch)], fill=(148, 163, 184), width=2)
    for r in range(4):
        for c, col_letter in enumerate(cols):
            draw.text((c * cw + 8, r * ch + 6), f"{col_letter}{r + 1}", fill=(71, 85, 105))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "fixtures" / "synthetic_shelf_grid.png"
    print(create_synthetic_shelf_png(target))
