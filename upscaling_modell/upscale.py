from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.0,
    strength: float = 1.5,
    threshold: int = 0,
) -> np.ndarray:
    """
    Wendet Unsharp Mask Schärfung an, die die Farben erhält.
    
    Args:
        image: Eingabebild (BGR oder Graustufen)
        sigma: Standardabweichung für Gaussian Blur (größer = stärkere Schärfung)
        strength: Stärke der Schärfung (1.0 = keine, 2.0 = sehr stark)
        threshold: Minimaler Unterschied für Schärfung (0 = überall)
    
    Returns:
        Geschärftes Bild mit erhaltenen Farben
    """
    # Unsharp Mask: Original - unscharfe Version
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    
    # Differenz zwischen Original und unscharf
    diff = cv2.subtract(image, blurred)
    
    # Geschärftes Bild = Original + gewichtete Differenz
    sharpened = cv2.addWeighted(image, strength, diff, strength - 1.0, 0)
    
    # Optional: Threshold für subtilere Schärfung
    if threshold > 0:
        mask = cv2.absdiff(image, blurred)
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else mask
        _, mask = cv2.threshold(mask, threshold, 255, cv2.THRESH_BINARY)
        mask = mask.astype(np.float32) / 255.0
        
        if len(image.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        
        result = cv2.addWeighted(image, 1.0, sharpened, 0.0, 0)
        result = np.where(mask > 0, sharpened, result)
        return result.astype(np.uint8)
    
    # Sicherstellen, dass Werte im gültigen Bereich bleiben
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def upscale_image(
    image: np.ndarray,
    scale_factor: float = 4.0,
    interpolation: int = cv2.INTER_LANCZOS4,
    sharpen: bool = True,
) -> np.ndarray:
    """
    Skaliert ein Bild hoch mit hoher Qualität und optionaler Schärfung.
    
    Args:
        image: Eingabebild als NumPy-Array
        scale_factor: Faktor um den das Bild vergrößert wird (z.B. 4.0 = 4x größer)
        interpolation: Interpolationsmethode (LANCZOS4 ist sehr gut für Zeichnungen)
        sharpen: Ob Unsharp Mask Schärfung angewendet werden soll
    
    Returns:
        Hochskaliertes und optional geschärftes Bild
    """
    height, width = image.shape[:2]
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)
    
    # Hochskalierung mit hochwertiger Interpolation
    upscaled = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation,
    )
    
    # Unsharp Mask Schärfung anwenden (erhält Farben)
    if sharpen:
        # Für größere Bilder etwas stärkere Schärfung
        sigma = max(0.5, scale_factor * 0.3)
        upscaled = unsharp_mask(upscaled, sigma=sigma, strength=1.3, threshold=5)
    
    return upscaled




def ensure_unique_filename(base_name: str, output_dir: Path) -> Path:
    """
    Stellt sicher, dass der Dateiname eindeutig ist.
    
    Args:
        base_name: Basis-Dateiname (z.B. "zeichnung_01.png")
        output_dir: Ausgabeverzeichnis
        
    Returns:
        Eindeutiger Pfad
    """
    output_path = output_dir / base_name
    if not output_path.exists():
        return output_path
    
    stem = output_path.stem
    suffix = output_path.suffix
    counter = 1
    while output_path.exists():
        new_name = f"{stem}_{counter}{suffix}"
        output_path = output_dir / new_name
        counter += 1
    
    return output_path


def process_images(
    input_dir: Path,
    output_dir: Path,
    scale_factor: float = 4.0,
    sharpen: bool = True,
) -> None:
    """
    Verarbeitet alle Bilder aus input_dir und skaliert sie hoch nach output_dir.
    
    Args:
        input_dir: Eingabeverzeichnis mit Bildern
        output_dir: Ausgabeverzeichnis für hochskalierte Bilder
        scale_factor: Faktor für Hochskalierung
    """
    # Ausgabeverzeichnis erstellen
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Alle Bilder sammeln (flach aus dem input Ordner)
    all_images = []
    for png_file in input_dir.glob("*.png"):
        if png_file.is_file():
            all_images.append(png_file)
    all_images = sorted(all_images)
    
    if not all_images:
        print(f"Keine PNG-Bilder in {input_dir} gefunden!")
        print(f"Bitte lege die Bilder, die hochskaliert werden sollen, in den Ordner: {input_dir}")
        return
    
    print(f"Gefunden: {len(all_images)} Bilder zum Verarbeiten")
    print(f"Skalierungsfaktor: {scale_factor}x")
    print(f"Input-Verzeichnis: {input_dir}")
    print(f"Output-Verzeichnis: {output_dir}")
    print("-" * 60)
    
    processed_count = 0
    
    for img_path in all_images:
        # Bild laden
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"⚠️  Konnte Bild nicht laden: {img_path}")
            continue
        
        # Bild hochskalieren und schärfen
        upscaled = upscale_image(image, scale_factor=scale_factor, sharpen=sharpen)
        
        # Hochskaliertes Bild speichern
        output_path = output_dir / img_path.name
        # Falls Dateiname bereits existiert, eindeutigen Namen erstellen
        output_path = ensure_unique_filename(img_path.name, output_dir)
        
        # Mit hoher Qualität speichern (PNG ist verlustfrei)
        cv2.imwrite(str(output_path), upscaled, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        
        original_size = f"{image.shape[1]}x{image.shape[0]}"
        new_size = f"{upscaled.shape[1]}x{upscaled.shape[0]}"
        
        print(f"✓ {img_path.name}")
        print(f"  Original: {original_size} → Hochskaliert: {new_size}")
        print(f"  Gespeichert: {output_path}")
        
        processed_count += 1
    
    print("-" * 60)
    print(f"✅ Fertig! {processed_count} Bilder verarbeitet.")
    print(f"📁 Hochskalierte Bilder: {output_dir}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Skaliert Bilder aus input/ hoch und speichert sie in output/"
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
        help="Ausgabeverzeichnis für hochskalierte Bilder (Standard: output/)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=4.0,
        help="Skalierungsfaktor (Standard: 4.0 = 4x größer)",
    )
    parser.add_argument(
        "--no-sharpen",
        action="store_true",
        help="Deaktiviere Schärfung (nur Hochskalierung)",
    )
    return parser


def main(args: list[str] | None = None) -> None:
    parser = build_argument_parser()
    parsed = parser.parse_args(args=args)
    
    if not parsed.input.exists():
        print(f"❌ Fehler: Eingabeverzeichnis existiert nicht: {parsed.input}")
        print(f"Bitte erstelle den Ordner oder lege Bilder hinein.")
        return
    
    process_images(
        input_dir=parsed.input,
        output_dir=parsed.output,
        scale_factor=parsed.scale,
        sharpen=not parsed.no_sharpen,
    )


if __name__ == "__main__":
    main()
