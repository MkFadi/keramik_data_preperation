from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np


def import_extract_module():
    import sys

    base_dir = Path(__file__).parent
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    import extract  # type: ignore

    return extract


def draw_regions_overlay(image: np.ndarray, regions: List) -> np.ndarray:
    overlay = image.copy()
    for idx, region in enumerate(regions, start=1):
        x, y, w, h = region.rect
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            overlay,
            str(idx),
            (x + 5, y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 50, 200),
            2,
            cv2.LINE_AA,
        )
    return overlay


def ensure_color(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 2 or image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def add_caption(image: np.ndarray, text: str) -> np.ndarray:
    bar_height = 15
    captioned = cv2.copyMakeBorder(
        image,
        0,
        bar_height,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(245, 245, 245),
    )
    cv2.putText(
        captioned,
        text,
        (8, image.shape[0] + bar_height - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
    return captioned


def pad_to_same_height(images: List[np.ndarray]) -> List[np.ndarray]:
    if not images:
        return images
    heights = [img.shape[0] for img in images]
    target = max(heights)
    padded: List[np.ndarray] = []
    for img in images:
        if img.shape[0] == target:
            padded.append(img)
            continue
        top = (target - img.shape[0]) // 2
        bottom = target - img.shape[0] - top
        padded.append(cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return padded


def concat_h(images: List[np.ndarray]) -> np.ndarray:
    if not images:
        raise ValueError("Keine Bilder zum Kombinieren.")
    padded = pad_to_same_height(images)
    return cv2.hconcat(padded)


def concat_v(images: List[np.ndarray]) -> np.ndarray:
    if not images:
        raise ValueError("Keine Bilder zum Kombinieren.")
    widths = [img.shape[1] for img in images]
    target = max(widths)
    padded: List[np.ndarray] = []
    for img in images:
        if img.shape[1] == target:
            padded.append(img)
            continue
        left = (target - img.shape[1]) // 2
        right = target - img.shape[1] - left
        padded.append(cv2.copyMakeBorder(img, 0, 0, left, right, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return cv2.vconcat(padded)


def visualize_region(extract_module, image_path: Path, region_index: int, output_dir: Path) -> Path:
    image = extract_module.load_image(image_path)
    binary = extract_module.binarize_for_region_detection(image)
    regions = extract_module.find_candidate_regions(binary)

    if region_index < 1 or region_index > len(regions):
        raise IndexError(f"Region {region_index} ist nicht vorhanden (gefunden: {len(regions)}).")

    selected = regions[region_index - 1]
    x, y, w, h = selected.rect

    overlay = draw_regions_overlay(image, regions)
    region_img = image[y : y + h, x : x + w]

    drawing_region, label_region = extract_module.split_region_into_drawing_and_label(region_img)
    isolated = extract_module.isolate_main_drawing(drawing_region)
    cropped = extract_module.crop_to_content(isolated)

    label_vis = label_region if label_region.size else np.full_like(region_img, 255)

    binary_color = ensure_color(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))

    labels = [
        "1. Originalseite",
        "2. Binärmaske",
        "3. Bounding-Boxes",
        "4. Ausgeschnittener Bereich",
        "5. Zeichnungsteil",
        "6. Beschriftungsbereich",
        "7. Kontur-Isolation",
        "8. Zuschnitt final",
    ]

    visuals = [
        ensure_color(image),
        binary_color,
        ensure_color(overlay),
        ensure_color(region_img),
        ensure_color(drawing_region),
        ensure_color(label_vis),
        ensure_color(isolated),
        ensure_color(cropped),
    ]

    images_with_captions = [add_caption(visual, text) for visual, text in zip(visuals, labels)]

    combined = concat_h(images_with_captions)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_region_{region_index}_pipeline.png"
    cv2.imwrite(str(output_path), combined)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualisiert die Verarbeitungsschritte für eine Zeichnungsregion.")
    parser.add_argument("--image", type=Path, required=True, help="Pfad zur Eingabeseite (z. B. Input_raw/2_r.png)")
    parser.add_argument("--region", type=int, default=1, help="Welche erkannte Region visualisiert werden soll (1-basiert).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "debug_pipeline",
        help="Ausgabeverzeichnis für das Pipeline-Bild.",
    )
    args = parser.parse_args()

    extract_module = import_extract_module()
    output_path = visualize_region(extract_module, args.image, args.region, args.output)
    print(f"Debug-Pipeline gespeichert unter: {output_path}")


if __name__ == "__main__":
    main()

