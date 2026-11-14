"""Render README figures directly from the published report (requires PyMuPDF)."""

from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
FIGURES = [
    (0, (55, 430, 558, 658), "overview.png"),
    (4, (55, 68, 558, 410), "humaneval-example.png"),
    (6, (55, 65, 558, 211), "benchmark-scores.png"),
]


def main():
    output = ROOT / "assets"
    output.mkdir(exist_ok=True)
    with fitz.open(ROOT / "Benchleaking.pdf") as report:
        for page, bounds, filename in FIGURES:
            report[page].get_pixmap(
                matrix=fitz.Matrix(3, 3), clip=fitz.Rect(bounds), alpha=False
            ).save(output / filename)


if __name__ == "__main__":
    main()
