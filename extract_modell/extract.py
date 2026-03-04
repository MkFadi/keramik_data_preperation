from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

try:
    import pytesseract  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    pytesseract = None


@dataclass(frozen=True)
class Region:
    index: int
    x: int
    y: int
    w: int
    h: int

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def load_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {image_path}")
    return image


def binarize_for_region_detection(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def find_candidate_regions(binary: np.ndarray, min_area: int = 4000, max_area_ratio: float = 0.35) -> List[Region]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = binary.shape[:2]
    page_area = height * width

    regions: List[Region] = []

    for idx, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        contour_area = cv2.contourArea(contour)

        if area < min_area:
            continue
        if contour_area / page_area > max_area_ratio:
            continue
        if w < 40 or h < 40:
            continue
        if x <= 5 and y <= 5 and w >= width - 10 and h >= height - 10:
            # Gesamte Seite – ignorieren
            continue

        regions.append(Region(index=idx, x=x, y=y, w=w, h=h))

    regions.sort(key=lambda r: (round(r.y / 100) * 100, r.x))
    return regions


def split_region_into_drawing_and_label(
    region_img: np.ndarray,
    fallback_ratio: float = 0.25,
    gap_rows: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    if region_img.size == 0:
        return region_img, region_img

    gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    row_activity = np.sum(binary > 0, axis=1)
    width = region_img.shape[1]
    activity_threshold = max(5, int(width * 0.01))
    content_rows = row_activity > activity_threshold

    bottom = len(content_rows) - 1
    while bottom >= 0 and not content_rows[bottom]:
        bottom -= 1

    if bottom < 0:
        split_index = max(0, int(region_img.shape[0] * (1 - fallback_ratio)))
        return region_img[:split_index, :], region_img[split_index:, :]

    gap_counter = 0
    split_index = None
    for idx in range(bottom, -1, -1):
        if content_rows[idx]:
            gap_counter = 0
        else:
            gap_counter += 1
            if gap_counter >= gap_rows:
                split_index = min(len(content_rows), idx + gap_rows)
                break

    if split_index is None or split_index > bottom:
        split_index = max(
            min(len(content_rows), int(region_img.shape[0] * (1 - fallback_ratio))),
            bottom + 1,
        )

    split_index = min(max(split_index, 0), region_img.shape[0])
    drawing_part = region_img[:split_index, :]
    label_part = region_img[split_index:, :]

    if label_part.size == 0:
        start = max(0, int(region_img.shape[0] * (1 - fallback_ratio)))
        label_part = region_img[start:, :]
        drawing_part = region_img[:start, :]

    return drawing_part, label_part


def isolate_main_drawing(drawing_img: np.ndarray, min_area_ratio: float = 0.002) -> np.ndarray:
    if drawing_img.size == 0:
        return drawing_img

    gray = cv2.cvtColor(drawing_img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return drawing_img

    area_limit = drawing_img.shape[0] * drawing_img.shape[1] * min_area_ratio
    candidates = [cnt for cnt in contours if cv2.contourArea(cnt) >= area_limit]
    if not candidates:
        candidates = contours

    main_contour = max(candidates, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(main_contour)

    margin = 6
    x0 = max(x - margin, 0)
    y0 = max(y - margin, 0)
    x1 = min(x + w + margin, drawing_img.shape[1])
    y1 = min(y + h + margin, drawing_img.shape[0])
    return drawing_img[y0:y1, x0:x1]


def crop_to_content(image: np.ndarray, padding: int = 5) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(binary)
    if coords is None:
        return image
    x, y, w, h = cv2.boundingRect(coords)
    x = max(x - padding, 0)
    y = max(y - padding, 0)
    max_x = min(x + w + padding, image.shape[1])
    max_y = min(y + h + padding, image.shape[0])
    return image[y:max_y, x:max_x]


def ensure_unique_name(name: str, existing: Sequence[str]) -> str:
    if name not in existing:
        return name

    counter = 1
    while f"{name}_{counter}" in existing:
        counter += 1
    return f"{name}_{counter}"


_pytesseract_warning_shown = False


def recognize_label_text(label_img: np.ndarray) -> str:
    global _pytesseract_warning_shown

    if label_img is None or label_img.size == 0:
        return ""

    if pytesseract is None:
        if not _pytesseract_warning_shown:
            print(
                "Hinweis: pytesseract ist nicht installiert – Labels werden nicht gelesen.\n"
                "Installiere es mit 'pip install pytesseract' und ggf. Tesseract OCR."
            )
            _pytesseract_warning_shown = True
        return ""

    gray = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inverted = cv2.bitwise_not(binary)
    inverted = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)

    config = "--psm 7 --oem 3"
    text = pytesseract.image_to_string(inverted, config=config, lang="eng")
    return text.strip()


def process_page(
    image_path: Path,
    output_dir: Path,
    min_area: int = 4000,
    debug: bool = False,
) -> List[Tuple[str, Path]]:
    image = load_image(image_path)
    binary = binarize_for_region_detection(image)
    regions = find_candidate_regions(binary, min_area=min_area)

    if not regions:
        raise RuntimeError("Keine passenden Zeichnungsbereiche gefunden.")

    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files: List[Tuple[str, Path]] = []
    used_names: List[str] = []

    for order, region in enumerate(regions, start=1):
        x, y, w, h = region.rect
        margin = 8
        x0 = max(x - margin, 0)
        y0 = max(y - margin, 0)
        x1 = min(x + w + margin, image.shape[1])
        y1 = min(y + h + margin, image.shape[0])
        region_img = image[y0:y1, x0:x1]

        drawing_region, label_img = split_region_into_drawing_and_label(region_img)
        isolated_drawing = isolate_main_drawing(drawing_region)
        cropped_drawing = crop_to_content(isolated_drawing)

        label_text = recognize_label_text(label_img)

        fallback_name = f"zeichnung_{order:02d}"
        unique_name = ensure_unique_name(fallback_name, used_names)
        used_names.append(unique_name)

        output_path = output_dir / f"{unique_name}.png"
        cv2.imwrite(str(output_path), cropped_drawing)
        saved_files.append((unique_name, output_path))

        if debug:
            label_info = f" label='{label_text}'" if label_text else ""
            print(f"[DEBUG] Region {order}: bbox=({x0},{y0},{x1},{y1}) -> '{unique_name}'{label_info}")
        elif label_text:
            print(f"[LABEL] {unique_name}: {label_text}")

    return saved_files


def collect_input_images(input_path: Path) -> List[Path]:
    if input_path.is_dir():
        images = sorted(
            [
                p
                for p in input_path.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            ]
        )
        if not images:
            raise FileNotFoundError(f"Keine unterstützten Bilddateien in {input_path} gefunden.")
        return images

    if input_path.is_file():
        if input_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            raise ValueError(f"Nicht unterstützter Dateityp: {input_path}")
        return [input_path]

    raise FileNotFoundError(f"Eingabepfad nicht gefunden: {input_path}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zeichnungen aus einer Vorlage extrahieren.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).parent / "Input_raw",
        help="Pfad zu einer Seite oder einem Ordner mit Seiten",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "output_zeichnungen",
        help="Ausgabeverzeichnis für einzelne Zeichnungen",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=4000,
        help="Minimale Bounding-Box-Fläche für Zeichnungen",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Zusätzliche Debug-Ausgaben anzeigen",
    )
    return parser


def main(args: Iterable[str] | None = None) -> None:
    parser = build_argument_parser()
    parsed = parser.parse_args(args=args)

    images = collect_input_images(parsed.input)
    total_exports = 0

    for image_path in images:
        page_output_dir = parsed.output / image_path.stem
        saved = process_page(
            image_path=image_path,
            output_dir=page_output_dir,
            min_area=parsed.min_area,
            debug=parsed.debug,
        )
        total_exports += len(saved)

        print(f"{image_path.name}: {len(saved)} Zeichnungen exportiert → {page_output_dir}")
        for name, path in saved:
            print(f"  - {name}: {path}")

    print(f"Gesamt exportiert: {total_exports} Zeichnungen aus {len(images)} Seite(n).")


if __name__ == "__main__":
    main()

