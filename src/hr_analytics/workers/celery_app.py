"""Celery app config."""

from __future__ import annotations

from celery import Celery

from hr_analytics.config import settings


celery_app = Celery(
    "hr_analytics",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.timezone = "Asia/Kolkata"
celery_app.conf.beat_schedule = {
    "nightly-batch-scoring": {
        "task": "hr_analytics.workers.tasks.batch_score_all_employees",
        "schedule": 60 * 60 * 24,
    }
}

celery_app.autodiscover_tasks(["hr_analytics.workers"])
