"""Background batch tasks."""

from __future__ import annotations

from celery import shared_task
from sqlalchemy import text

from hr_analytics.db.models import BatchJobLog, PredictionRecord
from hr_analytics.db.session import get_db_context
from hr_analytics.services.predict_service import get_model_service


@shared_task(name="hr_analytics.workers.tasks.batch_score_all_employees")
def batch_score_all_employees() -> dict[str, int | str]:
    service = get_model_service()
    from hr_analytics.api.schemas import EmployeeInput

    with get_db_context() as db:
        employees = db.execute(text("SELECT id, payload FROM employee_records")).fetchall()

        scored = 0
        for row in employees:
            payload = row.payload
            employee = EmployeeInput(**payload)
            result = service.predict_all(employee)

            pred_row = PredictionRecord(
                employee_id=row.id,
                attrition_probability=result["attrition_probability"],
                performance_prediction=result["predicted_performance_rating"],
                engagement_cluster=result["engagement_cluster"],
                risk_index=result["risk_index"],
                high_risk=result["high_risk"],
            )
            db.add(pred_row)
            scored += 1

        log = BatchJobLog(
            job_name="nightly_batch_scoring",
            status="success",
            message=f"Scored {scored} employees",
        )
        db.add(log)
        db.commit()

    return {"status": "success", "scored": scored}
