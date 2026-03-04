from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class DividerDetection:
    divider_x: int
    confidence: float


def load_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {image_path}")
    return image


def prepare_masks(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, line_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fill_mask = np.zeros_like(gray)
    if contours:
        cv2.drawContours(fill_mask, contours, -1, 255, thickness=cv2.FILLED)

    return line_mask, fill_mask


def find_divider(line_mask: np.ndarray, fill_mask: np.ndarray) -> DividerDetection:
    coords = np.column_stack(np.where(fill_mask > 0))
    h, w = fill_mask.shape
    if coords.size == 0:
        return DividerDetection(divider_x=w // 2, confidence=0.0)

    x_coords = coords[:, 1]
    x_min = int(np.min(x_coords))
    x_max = int(np.max(x_coords))

    search_range = max(x_max - x_min, 1)
    start = x_min + search_range // 4
    end = x_min + (3 * search_range) // 4
    start = max(x_min, min(start, x_max))
    end = max(start + 1, min(end, x_max))

    slice_mask = line_mask[:, start:end]
    if slice_mask.size == 0:
        return DividerDetection(divider_x=(x_min + x_max) // 2, confidence=0.0)

    column_counts = np.sum(slice_mask > 0, axis=0)
    if column_counts.size == 0:
        return DividerDetection(divider_x=(x_min + x_max) // 2, confidence=0.0)

    best_idx = int(np.argmax(column_counts))
    best_count = float(column_counts[best_idx])
    divider = start + best_idx

    confidence = best_count / max(h, 1)
    if confidence < 0.2:
        divider = (x_min + x_max) // 2
        confidence = 0.0

    return DividerDetection(divider_x=divider, confidence=confidence)


def apply_left_outline(
    image: np.ndarray,
    line_mask: np.ndarray,
    fill_mask: np.ndarray,
    divider_x: int,
    color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    result = image.copy()
    h, w = fill_mask.shape
    divider_x = int(np.clip(divider_x, 0, w))

    gradient_kernel = np.ones((3, 3), np.uint8)
    edge_mask = cv2.morphologyEx(line_mask, cv2.MORPH_GRADIENT, gradient_kernel)
    edge_mask = cv2.bitwise_and(edge_mask, fill_mask)

    if divider_x < w:
        edge_mask[:, divider_x:] = 0

    result[edge_mask > 0] = color
    return result


def process_image(image_path: Path, output_dir: Path, debug: bool = False) -> Tuple[Path, DividerDetection]:
    image = load_image(image_path)
    line_mask, fill_mask = prepare_masks(image)

    detection = find_divider(line_mask, fill_mask)
    result = apply_left_outline(image, line_mask, fill_mask, detection.divider_x)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / image_path.name
    cv2.imwrite(str(output_path), result)

    if debug:
        debug_overlay = image.copy()
        cv2.line(debug_overlay, (detection.divider_x, 0), (detection.divider_x, image.shape[0]), (0, 255, 0), 1)
        result_outline = result.copy()
        combined = np.hstack([debug_overlay, result_outline])
        overlay_path = output_dir / f"{image_path.stem}_debug.png"
        cv2.imwrite(str(overlay_path), combined)

    return output_path, detection


def collect_input_images(directory: Path) -> List[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Eingabeverzeichnis nicht gefunden: {directory}")

    images = sorted(
        [p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}]
    )
    if not images:
        raise FileNotFoundError(f"Keine Bilddateien in {directory} gefunden.")
    return images


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Linke Profilhälfte mit Schwarz füllen.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).parent / "input_filling",
        help="Verzeichnis mit Eingabebildern",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "output_filling",
        help="Verzeichnis für Ausgabebilder",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug-Overlay mit erkannter Trennlinie speichern",
    )
    return parser


def main(args: Iterable[str] | None = None) -> None:
    parser = build_argument_parser()
    parsed = parser.parse_args(args=args)

    images = collect_input_images(parsed.input)
    total = 0

    for image_path in images:
        output_path, detection = process_image(image_path, parsed.output, debug=parsed.debug)
        total += 1
        print(
            f"{image_path.name} → {output_path.name} "
            f"(Trennlinie x={detection.divider_x}, Konfidenz={detection.confidence:.2f})"
        )

    print(f"{total} Bild(er) verarbeitet. Ausgabeordner: {parsed.output}")


if __name__ == "__main__":
    main()

