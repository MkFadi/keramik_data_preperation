# Keramik Projekt – Bild-Pipeline

Dieses Repository enthält mehrere kleine Python-Module/Skripte, um Keramik-Zeichnungen aus Vorlagen zu **extrahieren**, **zu splitten**, **Linien zu verbessern**, **Profilhälften zu füllen** und Ergebnisse **hochzuskalieren**.

## Überblick (Module)

- **`extract_modell/`**: erkennt Zeichnungsbereiche auf Seitenvorlagen und exportiert einzelne Zeichnungen als PNG.
- **`split_modell/`**: erkennt eine vertikale Trennlinie (Vorder-/Rückansicht) und schneidet Bilder in links/rechts.
- **`line_enhance/`**: macht Linien kontinuierlicher (`enhance_lines.py`) oder zeichnet eine dünne Overlay-Linie (`draw_green_overlay.py`).
- **`filling_modell/`**: füllt die **linke** Profilhälfte (entlang erkannter Trennlinie/Umriss) für weitere Verarbeitung/Visualisierung.
- **`upscaling_modell/`**: skaliert PNGs hochwertig hoch (LANCZOS) und schärft optional (Unsharp Mask).

## Voraussetzungen

- **Python** (empfohlen: 3.10+)
- **Abhängigkeiten (pip)**:
  - `opencv-python`
  - `numpy`
  - optional:
    - `scipy` (nur für `line_enhance/draw_green_overlay.py` – B‑Spline Glättung; fällt sonst automatisch auf “ohne Glättung” zurück)
    - `pytesseract` + **Tesseract OCR** (optional in `extract_modell/extract.py`, um Beschriftungen zu lesen; das Skript funktioniert auch ohne)

Installation (Beispiel):

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install opencv-python numpy scipy pytesseract
```

Falls du OCR nutzen willst (macOS Beispiel):

```bash
brew install tesseract
```

## Quickstart: typische Pipeline

Die Module sind bewusst getrennt. Ein typischer Ablauf ist:

1) **Seitenvorlage → Einzelzeichnungen extrahieren**

```bash
python extract_modell/extract.py --input extract_modell/Input_raw --output extract_modell/output_zeichnungen
```

2) **Einzelzeichnung → links/rechts splitten**

```bash
python split_modell/split.py --input split_modell/input --output split_modell/output
```

3) **Linien verbessern** (eine von zwei Varianten)

- Kontinuität durch Morphologie (zurückhaltend):

```bash
python line_enhance/enhance_lines.py --input line_enhance/input --output line_enhance/output
```

- Dünne Overlay-Linie (grün oder schwarz), optional nur “Linie auf weiß”:

```bash
python line_enhance/draw_green_overlay.py --input line_enhance/input --output line_enhance/output
python line_enhance/draw_green_overlay.py --input line_enhance/input --output line_enhance/output --extract --black
```

4) **Linke Profilhälfte füllen**

```bash
python filling_modell/filling.py --input filling_modell/input_filling --output filling_modell/output_filling --debug
```

5) **Finale Bilder hochskalieren**

```bash
python upscaling_modell/upscale.py --input upscaling_modell/input --output upscaling_modell/output --scale 4
```

## Details pro Modul

### `extract_modell` – Zeichnungen aus Vorlagen extrahieren

- **Script**: `extract_modell/extract.py`
- **Standardpfade**:
  - Input: `extract_modell/Input_raw/`
  - Output: `extract_modell/output_zeichnungen/<seitenname>/zeichnung_XX.png`
- **Wichtige Optionen**:
  - `--min-area`: minimale Bounding-Box-Fläche für Kandidaten (Standard: `4000`)
  - `--debug`: zusätzliche Debug-Ausgaben
- **Hinweis zu OCR**: Wenn `pytesseract` fehlt, wird nur einmal ein Hinweis ausgegeben und ohne Label-Erkennung weitergemacht.

**Region-Pipeline visualisieren (Debug):**

- **Script**: `extract_modell/debug_pipeline.py`
- Erzeugt ein kombiniertes “Pipeline”-Bild (Original → Binärmaske → Bounding-Boxes → Zuschnitte …):

```bash
python extract_modell/debug_pipeline.py --image extract_modell/Input_raw/<datei>.png --region 1 --output extract_modell/debug_pipeline
```

### `split_modell` – Vorder-/Rückansicht trennen

- **Script**: `split_modell/split.py`
- **Standardpfade**:
  - Input: `split_modell/input/`
  - Output: `split_modell/output/` (`*_left.png`, `*_right.png`, optional `*_debug.png`)
- **Optionen**:
  - `--debug`: speichert Debugbild mit eingezeichneter Trennlinie (und Kombination)
  - `--verbose`/`-v`: sehr detaillierte Schritt-für-Schritt-Ausgabe (z. B. für Präsentation)

### `line_enhance` – Linien nachbearbeiten

- **Morphologie**: `line_enhance/enhance_lines.py`
  - Arbeitet konservativ: Erosion → sehr kleines `MORPH_CLOSE` (Kernel 2×2, 1 Iteration), um nur **sehr kleine Lücken** zu schließen.
  - Optionen: `--erode`, `--close-kernel`, `--close-iterations`

- **Overlay/Neuzeichnung**: `line_enhance/draw_green_overlay.py`
  - Konturen → optional B‑Spline Glättung (`scipy`) → dünne Polylines auf Canvas.
  - Optionen: `--extract`, `--black`, `--thin`, `--darken`, `--supersample`

### `filling_modell` – linke Profilhälfte “füllen”

- **Script**: `filling_modell/filling.py`
- **Standardpfade**:
  - Input: `filling_modell/input_filling/`
  - Output: `filling_modell/output_filling/`
- **Debug**:
  - `--debug` erzeugt zusätzlich ein `*_debug.png` mit Trennlinie/Overlay.

### `upscaling_modell` – hochskalieren + schärfen

- **Script**: `upscaling_modell/upscale.py`
- **Standardpfade**:
  - Input: `upscaling_modell/input/` (flach, aktuell nur `*.png`)
  - Output: `upscaling_modell/output/`
- **Optionen**:
  - `--scale`: Skalierungsfaktor (Default 4.0)
  - `--no-sharpen`: deaktiviert Unsharp Mask

## Eingabe-/Ausgabeformate

- Unterstützte Eingabeformate (je nach Modul): `png`, `jpg/jpeg`, `tif/tiff`
- Viele Skripte arbeiten standardmäßig mit projektlokalen `input/` und `output/` Ordnern im jeweiligen Modul.

## Troubleshooting

- **“Bild konnte nicht geladen werden …”**: Pfad/Dateiname prüfen, unterstütztes Format nutzen.
- **OCR liefert nichts**: `pytesseract` installieren und sicherstellen, dass Tesseract systemweit verfügbar ist (z. B. `brew install tesseract`).
- **`draw_green_overlay.py` ohne SciPy**: ist ok – Glättung wird dann automatisch übersprungen.

---

Wenn du willst, kann ich die README noch um **Beispielbilder/Before‑After** aus deinen `input/`/`output/` Ordnern ergänzen und die Pipeline als “End‑to‑End” Abschnitt dokumentieren.

