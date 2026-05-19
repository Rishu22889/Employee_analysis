"""PDF report generation service."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from sqlalchemy.orm import Session

from hr_analytics.config import settings
from hr_analytics.db.models import PredictionRecord
from hr_analytics.utils.io import ensure_dir


def generate_workforce_pdf_report(db: Session) -> Path:
    records = db.query(PredictionRecord).all()

    count = len(records)
    high_risk_count = sum(r.high_risk for r in records) if count else 0
    avg_attrition_prob = (
        sum(r.attrition_probability for r in records) / count if count else 0.0
    )
    avg_perf = sum(r.performance_prediction for r in records) / count if count else 0.0

    report_dir = ensure_dir(settings.artifact_dir / "reports")
    pdf_path = report_dir / "workforce_analytics_report.pdf"

    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(2 * cm, height - 2 * cm, "Workforce Analytics Report")

    c.setFont("Helvetica", 11)
    y = height - 3.5 * cm
    lines = [
        f"Total scored employees: {count}",
        f"Average attrition probability: {avg_attrition_prob:.3f}",
        f"Average predicted performance rating: {avg_perf:.3f}",
        f"High-risk employees: {high_risk_count}",
        "",
        "Strategic recommendations:",
        "1. Prioritize high-risk employees for manager intervention.",
        "2. Address overtime hotspots through staffing reallocation.",
        "3. Tie compensation reviews to low-income high-risk cohorts.",
        "4. Maintain quarterly engagement pulse checks by department.",
    ]

    for line in lines:
        c.drawString(2 * cm, y, line)
        y -= 0.7 * cm

    c.save()
    return pdf_path
