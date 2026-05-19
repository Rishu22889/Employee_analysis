"""Project constants and schema metadata."""

from __future__ import annotations

TARGET_ATTRITION = "Attrition"
TARGET_PERFORMANCE = "PerformanceRating"

CONSTANT_COLUMNS = ["EmployeeCount", "Over18", "StandardHours"]
ID_COLUMNS = ["EmployeeNumber"]

HIGH_CARDINALITY_COLS = ["JobRole", "EducationField"]

CATEGORICAL_COLUMNS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

SATISFACTION_COLUMNS = [
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "WorkLifeBalance",
    "JobInvolvement",
]

FEATURE_COLUMNS = [
    "Age",
    "BusinessTravel",
    "DailyRate",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EnvironmentSatisfaction",
    "Gender",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MaritalStatus",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "OverTime",
    "PercentSalaryHike",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

BUSINESS_TRAVEL_VALUES = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
DEPARTMENT_VALUES = ["Sales", "Research & Development", "Human Resources"]
EDUCATION_FIELD_VALUES = [
    "Life Sciences",
    "Medical",
    "Marketing",
    "Technical Degree",
    "Human Resources",
    "Other",
]
JOB_ROLE_VALUES = [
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
MARITAL_STATUS_VALUES = ["Single", "Married", "Divorced"]
GENDER_VALUES = ["Male", "Female"]
OVERTIME_VALUES = ["Yes", "No"]
