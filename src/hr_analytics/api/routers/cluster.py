"""Engagement clustering endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from hr_analytics.api.auth import get_current_user
from hr_analytics.api.schemas import EmployeeInput, EngagementClusterResponse
from hr_analytics.services.predict_service import ModelService, get_model_service


router = APIRouter(prefix="/cluster", tags=["cluster"])


@router.post("/engagement", response_model=EngagementClusterResponse)
def cluster_engagement(
    employee: EmployeeInput,
    _: str = Depends(get_current_user),
    service: ModelService = Depends(get_model_service),
):
    result = service.predict_all(employee)
    return EngagementClusterResponse(engagement_cluster=result["engagement_cluster"])
