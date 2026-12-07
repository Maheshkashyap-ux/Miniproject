from scripts.generate_wound_report import generate_pdf


def test_pdf_report_creation(tmp_path):
    output = generate_pdf(tmp_path / "report.pdf", "W-TEST", [{"observed_at": "2026-12-07", "area_pixels": 1000}])

    assert output.exists()
    assert output.stat().st_size > 100
