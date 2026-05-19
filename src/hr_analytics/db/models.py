"""Database models."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from hr_analytics.db.base import Base


class EmployeeRecord(Base):
    __tablename__ = "employee_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_number: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    department: Mapped[str] = mapped_column(String(128), nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    predictions: Mapped[list[PredictionRecord]] = relationship(
        "PredictionRecord", back_populates="employee", cascade="all, delete-orphan"
    )


class PredictionRecord(Base):
    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(ForeignKey("employee_records.id"), nullable=False)

    attrition_probability: Mapped[float] = mapped_column(Float, nullable=False)
    performance_prediction: Mapped[float] = mapped_column(Float, nullable=False)
    engagement_cluster: Mapped[int] = mapped_column(Integer, nullable=False)
    risk_index: Mapped[float] = mapped_column(Float, nullable=False)
    high_risk: Mapped[int] = mapped_column(Integer, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    employee: Mapped[EmployeeRecord] = relationship("EmployeeRecord", back_populates="predictions")


class BatchJobLog(Base):
    __tablename__ = "batch_job_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_name: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    message: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
