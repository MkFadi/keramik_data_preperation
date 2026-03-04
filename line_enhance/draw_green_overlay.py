"""
draw_green_overlay.py – Malt die Zeichnung als sehr dünne Linie nach (single-pixel).

Konturen + B-Spline für glatte Kurven. --black für schwarze Linie statt grün.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np


def load_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {image_path}")
    return image


def smooth_curve(points: np.ndarray, num_points: int = 100) -> np.ndarray:
    """Interpoliert Punkte zu einer glatten Kurve (B-Spline), s=0 = exakt durch Punkte."""
    points = np.array(points, dtype=np.float64)
    if len(points) < 3:
        return points.astype(np.int32)

    try:
        from scipy.interpolate import splprep, splev
        k = min(3, len(points) - 1)
        tck, u = splprep([points[:, 0], points[:, 1]], s=0, per=0, k=k)
        u_new = np.linspace(0, 1, num_points)
        x_new, y_new = splev(u_new, tck)
        pts = np.column_stack([x_new, y_new])
        return np.clip(pts, 0, 1e6).astype(np.int32)
    except Exception:
        return points.astype(np.int32)


def draw_green_overlay(
    image: np.ndarray,
    *,
    threshold: int = 240,
    line_thickness: int = 1,
    min_contour_area: int = 50,
    extract_only: bool = False,
    supersample: int = 12,
    line_color: str = "black",
    thin_factor: float = 0.5,
    darken: float = 0.2,
) -> np.ndarray:
    """
    Malt die Zeichnung mit sehr dünner (1 px) Linie nach.
    line_color: "black" oder "green"
    thin_factor: < 1 = dünnere Linie (z.B. 0.5 = halbe Dicke)
    darken: Linie abdunkeln (0.2–1.0, kleiner = dunkler)
    """
    h, w = image.shape[:2]
    scale = max(2, supersample)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    if extract_only:
        canvas = np.ones((h * scale, w * scale, 3), dtype=np.uint8) * 255
    else:
        canvas = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    color = (0, 0, 0) if line_color == "black" else (0, 255, 0)  # BGR
    thickness_hr = max(1, int(line_thickness * scale * thin_factor))
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_contour_area:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64) * scale
        # Viele Punkte: ~1 Punkt pro Pixel auf dem hochauflösenden Canvas
        perimeter = cv2.arcLength(cnt, True)
        n_pts = max(400, int(perimeter * scale))
        smooth_pts = smooth_curve(pts, num_points=n_pts)
        smooth_pts = np.array(smooth_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            canvas, [smooth_pts], isClosed=True, color=color,
            thickness=thickness_hr, lineType=cv2.LINE_AA
        )

    if scale > 1:
        result = cv2.resize(
            canvas, (w, h),
            interpolation=cv2.INTER_AREA if extract_only else cv2.INTER_LANCZOS4
        )
        if extract_only and darken < 1.0:
            # Linie abdunkeln: Nicht-Weiß-Pixel Richtung Schwarz
            gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mask = gray < 254
            gray[mask] = gray[mask] * darken
            gray = np.clip(gray, 0, 255).astype(np.uint8)
            result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return result
    return canvas


def collect_images(directory: Path, exclude_derived: bool = True) -> List[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Verzeichnis nicht gefunden: {directory}")
    images = [
        p for p in directory.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    ]
    if exclude_derived:
        images = [p for p in images if "_green" not in p.stem and "_line_only" not in p.stem]
    return sorted(images)


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grüne, kurvige Linie über Zeichnung legen")
    base = Path(__file__).parent
    parser.add_argument("--input", "-i", type=Path, default=base / "input")
    parser.add_argument("--output", "-o", type=Path, default=base / "output")
    parser.add_argument("--thickness", "-t", type=int, default=1, help="Linienstärke (1=single-pixel)")
    parser.add_argument("--extract", "-e", action="store_true", help="Nur Linie auf weißem Hintergrund (ohne Zeichnung)")
    parser.add_argument("--supersample", "-s", type=int, default=12, help="Auflösungsfaktor für scharfe Linien (Standard: 12)")
    parser.add_argument("--black", "-b", action="store_true", help="Schwarze Linie statt grün")
    parser.add_argument("--thin", type=float, default=0.5, help="Dünnefaktor 0.3–1.0 (Standard: 0.5 = sehr dünn)")
    parser.add_argument("--darken", "-d", type=float, default=0.2, help="Linie abdunkeln 0.1–1.0 (kleiner = dunkler, Standard: 0.2)")
    parsed = parser.parse_args(args=args)

    images = collect_images(parsed.input)
    parsed.output.mkdir(parents=True, exist_ok=True)

    line_color = "black" if parsed.black else "green"
    print(f"Eingabe: {parsed.input} → Ausgabe: {parsed.output}")
    if parsed.extract:
        print(f"[Modus: Linie extrahieren, Farbe={line_color}, dünn={parsed.thin}, dunkel={parsed.darken}, supersample={parsed.supersample}]")
    print("-" * 50)

    for path in images:
        img = load_image(path)
        out = draw_green_overlay(
            img,
            line_thickness=parsed.thickness,
            extract_only=parsed.extract,
            supersample=parsed.supersample,
            line_color=line_color,
            thin_factor=parsed.thin,
            darken=parsed.darken,
        )
        suffix = "_line_only" if parsed.extract else ("_green" if not parsed.black else "_black")
        out_path = parsed.output / f"{path.stem}{suffix}{path.suffix}"
        cv2.imwrite(str(out_path), out)
        print(f"✓ {path.name} → {out_path.name}")

    print("-" * 50)
    print(f"✅ {len(images)} Bild(er) verarbeitet.")


if __name__ == "__main__":
    main()
