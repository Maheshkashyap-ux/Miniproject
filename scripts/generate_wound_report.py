"""Generate a privacy-conscious wound observation text/PDF report."""

from __future__ import annotations

import argparse
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

DISCLAIMER = (
    "WoundTrack Edge provides AI-assisted image analysis and wound-area measurements for monitoring support. "
    "It is not a substitute for professional medical assessment. Clinical decisions must be made by qualified healthcare professionals."
)


def generate_pdf(output_path: Path, wound_id: str, observations: list[dict]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4
    pdf.setTitle(f"WoundTrack Edge Report - {wound_id}")
    pdf.drawString(40, height - 50, f"WoundTrack Edge - Wound {wound_id}")
    pdf.drawString(40, height - 75, "Observation history")

    y = height - 110
    if observations:
        for observation in observations:
            line = f"{observation.get('observed_at', 'Unknown date')} | {observation.get('area_pixels', 'Unknown')} pixels"
            pdf.drawString(40, y, line)
            y -= 18
            if y < 100:
                pdf.showPage()
                y = height - 50
    else:
        pdf.drawString(40, y, "No observations recorded")

    y = max(y - 30, 80)
    pdf.setFont("Helvetica", 8)
    text = pdf.beginText(40, y)
    for chunk in [DISCLAIMER[i:i + 90] for i in range(0, len(DISCLAIMER), 90)]:
        text.textLine(chunk)
    pdf.drawText(text)
    pdf.save()
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wound-id", required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/wound_report.pdf"))
    args = parser.parse_args()
    generate_pdf(args.output, args.wound_id, [])
    print(str(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
