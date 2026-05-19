"""Pydantic schemas for API input and output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class EmployeeInput(BaseModel):
    Age: int = Field(ge=18, le=65)
    BusinessTravel: Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    DailyRate: int = Field(ge=100, le=2000)
    Department: Literal["Sales", "Research & Development", "Human Resources"]
    DistanceFromHome: int = Field(ge=0, le=40)
    Education: int = Field(ge=1, le=5)
    EducationField: Literal[
        "Life Sciences",
        "Medical",
        "Marketing",
        "Technical Degree",
        "Human Resources",
        "Other",
    ]
    EnvironmentSatisfaction: int = Field(ge=1, le=4)
    Gender: Literal["Male", "Female"]
    HourlyRate: int = Field(ge=20, le=120)
    JobInvolvement: int = Field(ge=1, le=4)
    JobLevel: int = Field(ge=1, le=5)
    JobRole: Literal[
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Sales Representative",
        "Research Director",
        "Human Resources",
    ]
    JobSatisfaction: int = Field(ge=1, le=4)
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    MonthlyIncome: int = Field(ge=1000, le=25000)
    MonthlyRate: int = Field(ge=2000, le=30000)
    NumCompaniesWorked: int = Field(ge=0, le=10)
    OverTime: Literal["Yes", "No"]
    PercentSalaryHike: int = Field(ge=10, le=30)
    RelationshipSatisfaction: int = Field(ge=1, le=4)
    StockOptionLevel: int = Field(ge=0, le=3)
    TotalWorkingYears: int = Field(ge=0, le=45)
    TrainingTimesLastYear: int = Field(ge=0, le=10)
    WorkLifeBalance: int = Field(ge=1, le=4)
    YearsAtCompany: int = Field(ge=0, le=40)
    YearsInCurrentRole: int = Field(ge=0, le=20)
    YearsSinceLastPromotion: int = Field(ge=0, le=20)
    YearsWithCurrManager: int = Field(ge=0, le=20)
    EmployeeNumber: int | None = Field(default=None, ge=1)

    @field_validator("YearsSinceLastPromotion")
    @classmethod
    def validate_promotion_years(cls, value: int, info):
        years_at_company = info.data.get("YearsAtCompany")
        if years_at_company is not None and value > years_at_company:
            raise ValueError("YearsSinceLastPromotion cannot exceed YearsAtCompany")
        return value


class AttritionPredictionResponse(BaseModel):
    attrition_probability: float
    predicted_attrition: int
    risk_index: float
    high_risk: int
    recommendation: str


class PerformancePredictionResponse(BaseModel):
    predicted_performance_rating: float


class EngagementClusterResponse(BaseModel):
    engagement_cluster: int


class FullPredictionResponse(BaseModel):
    attrition: AttritionPredictionResponse
    performance: PerformancePredictionResponse
    engagement: EngagementClusterResponse


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
