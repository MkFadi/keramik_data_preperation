"""
enhance_lines.py – Linien in Zeichnungen kontinuierlicher machen

Ablauf:
1. EROSION: Linien zuerst dünner machen (Pixel entfernen)
2. MORPH_CLOSE mit minimalem Kernel (2×2, 1 Iteration): Nur Lücken von ~1 Pixel
   schließen – verbindet nur Segmente, die sehr eng beieinander liegen.
   Keine Verbindung von weit auseinander liegenden Komponenten.

Nutzt: input/ und output/ im gleichen Ordner.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np


def load_image(image_path: Path) -> np.ndarray:
    """Lädt ein Bild."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {image_path}")
    return image


def enhance_lines(
    image: np.ndarray,
    *,
    threshold: int = 240,
    erode_size: int = 1,
    close_kernel: int = 2,
    close_iterations: int = 1,
) -> np.ndarray:
    """
    Macht Linien dünner, schließt nur sehr enge Lücken (1 Pixel).

    Args:
        image: Eingabebild (Farb- oder Graustufen)
        threshold: Schwellwert für Linien (Pixel < threshold = Linie)
        erode_size: Kernel für Erosion (Linien dünner, Standard 1 = 2×2)
        close_kernel: Kernel für MORPH_CLOSE – nur 2 = minimale Lücken (1 px)
        close_iterations: 1 Iteration, damit weit getrennte Teile nicht verbunden werden

    Returns:
        Verbessertes Bild (gleiches Format wie Eingabe)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, line_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    # line_mask: Linien = 255 (weiß), Hintergrund = 0 (schwarz)

    # 1. EROSION: Linien dünner machen (optional)
    if erode_size > 0:
        ke = erode_size
        kernel_erode = np.ones((ke + 1, ke + 1), np.uint8)  # erode=1 → 2×2
        thinned = cv2.erode(line_mask, kernel_erode)
    else:
        thinned = line_mask

    # 2. MORPH_CLOSE mit minimalem Kernel: Nur 1-Pixel-Lücken schließen
    #    Verbindet nur Segmente, die direkt benachbart sind (sehr eng)
    kc = max(2, min(close_kernel, 3))  # 2 oder 3 – nichts größeres
    kernel_close = np.ones((kc, kc), np.uint8)
    enhanced = cv2.morphologyEx(thinned, cv2.MORPH_CLOSE, kernel_close, iterations=close_iterations)

    # Zurück zu: Dunkle Linien auf hellem Hintergrund (Original-Look)
    result_gray = 255 - enhanced

    # Als 3-Kanal-Bild wie Eingabe zurückgeben
    if len(image.shape) == 3:
        return cv2.cvtColor(result_gray, cv2.COLOR_GRAY2BGR)
    return result_gray


def collect_images(directory: Path) -> List[Path]:
    """Sammelt Bilddateien aus dem Verzeichnis."""
    if not directory.exists():
        raise FileNotFoundError(f"Verzeichnis nicht gefunden: {directory}")
    images = sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )
    if not images:
        raise FileNotFoundError(f"Keine Bilder in {directory}")
    return images


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Linien in Zeichnungen kontinuierlicher machen"
    )
    base = Path(__file__).parent
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=base / "input",
        help="Eingabeverzeichnis",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=base / "output",
        help="Ausgabeverzeichnis",
    )
    parser.add_argument(
        "--erode",
        type=int,
        default=1,
        help="Erosion: Linien dünner (0=aus, 1=leicht, 2=stärker, Standard: 1)",
    )
    parser.add_argument(
        "--close-kernel",
        type=int,
        default=2,
        help="MORPH_CLOSE Kernel – nur 2: minimale Lücken (~1 px), Standard: 2",
    )
    parser.add_argument(
        "--close-iterations",
        type=int,
        default=1,
        help="MORPH_CLOSE Iterationen (1=sehr zurückhaltend, Standard: 1)",
    )
    parsed = parser.parse_args(args=args)

    images = collect_images(parsed.input)
    parsed.output.mkdir(parents=True, exist_ok=True)

    print(f"Eingabe: {parsed.input}")
    print(f"Ausgabe: {parsed.output}")
    print(f"Parameter: erode={parsed.erode}, close_kernel={parsed.close_kernel}, close_iter={parsed.close_iterations}")
    print("-" * 50)

    for path in images:
        img = load_image(path)
        out = enhance_lines(
            img,
            erode_size=parsed.erode,
            close_kernel=parsed.close_kernel,
            close_iterations=parsed.close_iterations,
        )
        out_path = parsed.output / path.name
        cv2.imwrite(str(out_path), out)
        print(f"✓ {path.name} → {out_path.name}")

    print("-" * 50)
    print(f"✅ {len(images)} Bild(er) verarbeitet.")


if __name__ == "__main__":
    main()
