"""
split.py – Keramikbilder an vertikaler Trennlinie splitten

KURZE ERKLÄRUNG:
---------------
Das Skript erkennt automatisch die mittlere vertikale Trennlinie in Keramik-Zeichnungen
(Vorder- und Rückansicht) und teilt sie in zwei separate Bilder.

ABLAUF:
1. Bild laden und in Graustufen konvertieren
2. Linien-Maske: dunkle Linien (Schwellwert 240) werden erkannt
3. Füll-Maske: geschlossene Konturen (Formen) werden gefüllt
4. Suchbereich: zwischen 25% und 75% der Objektbreite
5. Trennlinie: Spalte mit meisten Linien-Pixeln = Mittellinie
6. Bild an dieser X-Koordinate in links/rechts aufteilen

Start: python split.py --input <ordner> --output <ordner> --debug --verbose
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class DividerDetection:
    divider_x: int
    confidence: float


@dataclass
class DividerDebugInfo:
    """Zusätzliche Infos für Verbose-Ausgabe."""
    x_min: int
    x_max: int
    search_start: int
    search_end: int
    best_column_count: int
    image_height: int


def load_image(image_path: Path) -> np.ndarray:
    """Lädt ein Bild."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {image_path}")
    return image


def prepare_masks(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Erstellt Masken für Linien und gefüllte Bereiche.
    
    Args:
        image: Eingabebild
        
    Returns:
        Tuple von (line_mask, fill_mask)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, line_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fill_mask = np.zeros_like(gray)
    if contours:
        cv2.drawContours(fill_mask, contours, -1, 255, thickness=cv2.FILLED)

    return line_mask, fill_mask


def find_divider(
    line_mask: np.ndarray,
    fill_mask: np.ndarray,
    return_debug: bool = False,
) -> DividerDetection | Tuple[DividerDetection, DividerDebugInfo]:
    """
    Findet die vertikale Trennlinie in der Mitte des Bildes.
    
    Args:
        line_mask: Maske mit Linien
        fill_mask: Maske mit gefüllten Bereichen
        return_debug: Wenn True, zusätzlich DividerDebugInfo zurückgeben
        
    Returns:
        DividerDetection bzw. (DividerDetection, DividerDebugInfo)
    """
    coords = np.column_stack(np.where(fill_mask > 0))
    h, w = fill_mask.shape
    if coords.size == 0:
        if return_debug:
            return DividerDetection(divider_x=w // 2, confidence=0.0), DividerDebugInfo(
                x_min=0, x_max=w, search_start=0, search_end=w,
                best_column_count=0, image_height=h
            )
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
        det = DividerDetection(divider_x=(x_min + x_max) // 2, confidence=0.0)
        if return_debug:
            return det, DividerDebugInfo(
                x_min, x_max, start, end, 0, h
            )
        return det

    column_counts = np.sum(slice_mask > 0, axis=0)
    if column_counts.size == 0:
        det = DividerDetection(divider_x=(x_min + x_max) // 2, confidence=0.0)
        if return_debug:
            return det, DividerDebugInfo(x_min, x_max, start, end, 0, h)
        return det

    best_idx = int(np.argmax(column_counts))
    best_count = int(column_counts[best_idx])
    divider = start + best_idx

    confidence = best_count / max(h, 1)
    if confidence < 0.2:
        divider = (x_min + x_max) // 2
        confidence = 0.0
        best_count = 0

    det = DividerDetection(divider_x=divider, confidence=confidence)
    if return_debug:
        return det, DividerDebugInfo(x_min, x_max, start, end, best_count, h)
    return det


def split_image_at_divider(
    image: np.ndarray,
    divider_x: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Schneidet ein Bild an der gegebenen X-Koordinate in zwei Teile.
    
    Args:
        image: Eingabebild
        divider_x: X-Koordinate der Trennlinie
        
    Returns:
        Tuple von (linkes Bild, rechtes Bild)
    """
    h, w = image.shape[:2]
    divider_x = int(np.clip(divider_x, 0, w))
    
    # Links: von 0 bis divider_x
    left_part = image[:, :divider_x].copy()
    
    # Rechts: von divider_x bis Ende
    right_part = image[:, divider_x:].copy()
    
    return left_part, right_part


def process_image(
    image_path: Path,
    output_dir: Path,
    debug: bool = False,
    verbose: bool = False,
) -> Tuple[Path, Path, DividerDetection]:
    """
    Verarbeitet ein Bild: findet Trennlinie, schneidet es und speichert beide Teile.
    
    Args:
        image_path: Pfad zum Eingabebild
        output_dir: Ausgabeverzeichnis
        debug: Ob Debug-Visualisierung gespeichert werden soll
        verbose: Detaillierte Debug-Ausgabe für Präsentation
        
    Returns:
        Tuple von (linkes Bild Pfad, rechtes Bild Pfad, DividerDetection)
    """
    def vprint(msg: str) -> None:
        if verbose:
            print(f"    {msg}")

    vprint("Schritt 1: Bild laden …")
    image = load_image(image_path)
    h, w = image.shape[:2]
    vprint(f"         → Größe: {w}×{h} Pixel (Breite×Höhe)")

    vprint("Schritt 2: Masken erstellen (Linien + gefüllte Bereiche) …")
    vprint("         Linien-Maske: Graustufen → Schwellwert 240 (THRESH_BINARY_INV)")
    vprint("         → Pixel mit Grauwert < 240 = dunkel = Linie → werden 255 (weiß)")
    vprint("         → Pixel ≥ 240 = hell = Hintergrund → werden 0 (schwarz)")
    vprint("         Füll-Maske: Morphologisch schließen (Lücken schließen) → Konturen")
    vprint("         → Konturen mit cv2.drawContours(..., FILLED) ausfüllen")
    line_mask, fill_mask = prepare_masks(image)
    line_pixels = int(np.sum(line_mask > 0))
    fill_pixels = int(np.sum(fill_mask > 0))
    vprint(f"         Zählung: np.sum(maske > 0) = Pixel mit Wert 255")
    vprint(f"         → Linien-Maske: {line_pixels} Pixel (erkennbare Linien)")
    vprint(f"         → Füll-Maske: {fill_pixels} Pixel (gefüllte Formen)")

    vprint("Schritt 3: Trennlinie suchen …")
    result = find_divider(line_mask, fill_mask, return_debug=verbose)
    if verbose:
        detection, dbg = result
        vprint(f"         Objekt-Bereich aus Füll-Maske: x_min={dbg.x_min}, x_max={dbg.x_max}")
        vprint(f"         Suchbereich (25%–75%): Spalten {dbg.search_start} bis {dbg.search_end}")
        vprint("         Pro Spalte: Linien-Pixel pro vertikale Spalte zählen (np.sum(..., axis=0))")
        vprint(f"         Spalte mit Max = Mittellinie: x={detection.divider_x} ({dbg.best_column_count} Pixel)")
        vprint(f"         Konfidenz = {dbg.best_column_count}/{dbg.image_height} = {detection.confidence:.2f}")
    else:
        detection = result

    vprint("Schritt 4: Bild aufteilen (Cropping) …")
    vprint("         NumPy-Slicing: image[zeilen, spalten]")
    vprint(f"         links:  image[:, :{detection.divider_x}]  → Spalten 0 bis {detection.divider_x-1}")
    vprint(f"         rechts: image[:, {detection.divider_x}:]  → Spalten {detection.divider_x} bis {w-1}")
    vprint(f"         → Links: {detection.divider_x} px breit | Rechts: {w - detection.divider_x} px breit")
    left_part, right_part = split_image_at_divider(image, detection.divider_x)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Dateinamen erstellen
    stem = image_path.stem
    suffix = image_path.suffix
    
    left_path = output_dir / f"{stem}_left{suffix}"
    right_path = output_dir / f"{stem}_right{suffix}"
    
    cv2.imwrite(str(left_path), left_part)
    cv2.imwrite(str(right_path), right_part)
    vprint(f"         → Gespeichert: {left_path.name} | {right_path.name}")

    if debug:
        # Debug-Visualisierung: Original mit Trennlinie
        debug_overlay = image.copy()
        cv2.line(
            debug_overlay,
            (detection.divider_x, 0),
            (detection.divider_x, image.shape[0]),
            (0, 255, 0),
            2,
        )
        # Kombiniert: Original | Links | Rechts
        combined = np.hstack([debug_overlay, left_part, right_part])
        debug_path = output_dir / f"{stem}_debug{suffix}"
        cv2.imwrite(str(debug_path), combined)
        if verbose:
            print(f"    Schritt 5: Debug-Bild gespeichert: {debug_path.name}")
    
    return left_path, right_path, detection


def collect_input_images(directory: Path) -> List[Path]:
    """
    Sammelt alle Bilddateien aus einem Verzeichnis.
    
    Args:
        directory: Verzeichnis mit Bildern
        
    Returns:
        Liste von Bildpfaden
    """
    if not directory.exists():
        raise FileNotFoundError(f"Eingabeverzeichnis nicht gefunden: {directory}")
    
    images = sorted(
        [
            p
            for p in directory.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        ]
    )
    if not images:
        raise FileNotFoundError(f"Keine Bilddateien in {directory} gefunden.")
    return images


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Schneidet Keramikbilder an der mittleren vertikalen Linie"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).parent / "input",
        help="Eingabeverzeichnis mit Bildern (Standard: input/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "output",
        help="Ausgabeverzeichnis für geschnittene Bilder (Standard: output/)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug-Visualisierung mit Trennlinie speichern",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Detaillierte Schritt-für-Schritt-Ausgabe (für Präsentation)",
    )
    return parser


def main(args: list[str] | None = None) -> None:
    parser = build_argument_parser()
    parsed = parser.parse_args(args=args)
    
    images = collect_input_images(parsed.input)
    total = 0
    
    print(f"Gefunden: {len(images)} Bilder zum Verarbeiten")
    print(f"Input-Verzeichnis: {parsed.input}")
    print(f"Output-Verzeichnis: {parsed.output}")
    if parsed.verbose:
        print("\n[Verbose-Modus: Zeigt jeden Verarbeitungsschritt]")
    print("-" * 60)
    
    for image_path in images:
        if parsed.verbose:
            print(f"\n📄 {image_path.name}")
        left_path, right_path, detection = process_image(
            image_path,
            parsed.output,
            debug=parsed.debug,
            verbose=parsed.verbose,
        )
        total += 1
        if not parsed.verbose:
            print(f"✓ {image_path.name}")
            print(f"  → Links: {left_path.name} | Rechts: {right_path.name}")
            print(f"  Trennlinie: x={detection.divider_x}, Konfidenz={detection.confidence:.2f}")
    
    print("-" * 60)
    print(f"✅ Fertig! {total} Bild(er) verarbeitet.")
    print(f"📁 Ausgabeordner: {parsed.output}")


if __name__ == "__main__":
    main()
