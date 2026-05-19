"""Report endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from hr_analytics.api.auth import get_current_user
from hr_analytics.db.session import get_db
from hr_analytics.services.report_service import generate_workforce_pdf_report


router = APIRouter(tags=["report"])


@router.get("/report")
def generate_report(
    _: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pdf_path = generate_workforce_pdf_report(db)
    return FileResponse(path=pdf_path, filename=pdf_path.name, media_type="application/pdf")
