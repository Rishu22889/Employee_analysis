"""Prediction endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from hr_analytics.api.auth import get_current_user
from hr_analytics.api.schemas import (
    AttritionPredictionResponse,
    EmployeeInput,
    FullPredictionResponse,
    PerformancePredictionResponse,
)
from hr_analytics.db.models import EmployeeRecord, PredictionRecord
from hr_analytics.db.session import get_db
from hr_analytics.services.predict_service import ModelService, get_model_service


router = APIRouter(prefix="/predict", tags=["predict"])


@router.post("/attrition", response_model=AttritionPredictionResponse)
def predict_attrition(
    employee: EmployeeInput,
    _: str = Depends(get_current_user),
    db: Session = Depends(get_db),
    service: ModelService = Depends(get_model_service),
):
    result = service.predict_all(employee)

    employee_row = EmployeeRecord(
        employee_number=employee.EmployeeNumber,
        department=employee.Department,
        payload=employee.model_dump(),
    )
    db.add(employee_row)
    db.flush()

    pred_row = PredictionRecord(
        employee_id=employee_row.id,
        attrition_probability=result["attrition_probability"],
        performance_prediction=result["predicted_performance_rating"],
        engagement_cluster=result["engagement_cluster"],
        risk_index=result["risk_index"],
        high_risk=result["high_risk"],
    )
    db.add(pred_row)
    db.commit()

    return AttritionPredictionResponse(
        attrition_probability=result["attrition_probability"],
        predicted_attrition=result["predicted_attrition"],
        risk_index=result["risk_index"],
        high_risk=result["high_risk"],
        recommendation=result["recommendation"],
    )


@router.post("/performance", response_model=PerformancePredictionResponse)
def predict_performance(
    employee: EmployeeInput,
    _: str = Depends(get_current_user),
    service: ModelService = Depends(get_model_service),
):
    result = service.predict_all(employee)
    return PerformancePredictionResponse(
        predicted_performance_rating=result["predicted_performance_rating"]
    )


@router.post("/all", response_model=FullPredictionResponse)
def predict_all(
    employee: EmployeeInput,
    _: str = Depends(get_current_user),
    service: ModelService = Depends(get_model_service),
):
    result = service.predict_all(employee)
    return FullPredictionResponse(
        attrition=AttritionPredictionResponse(
            attrition_probability=result["attrition_probability"],
            predicted_attrition=result["predicted_attrition"],
            risk_index=result["risk_index"],
            high_risk=result["high_risk"],
            recommendation=result["recommendation"],
        ),
        performance=PerformancePredictionResponse(
            predicted_performance_rating=result["predicted_performance_rating"]
        ),
        engagement=EngagementClusterResponse(engagement_cluster=result["engagement_cluster"]),
    )
