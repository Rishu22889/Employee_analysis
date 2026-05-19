"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from hr_analytics.api.auth import router as auth_router
from hr_analytics.api.middleware import JWTAuthMiddleware
from hr_analytics.api.routers.cluster import router as cluster_router
from hr_analytics.api.routers.predict import router as predict_router
from hr_analytics.api.routers.report import router as report_router
from hr_analytics.db.session import init_db


app = FastAPI(title="HR Analytics Platform", version="0.1.0")
app.add_middleware(JWTAuthMiddleware)

app.include_router(auth_router)
app.include_router(predict_router)
app.include_router(cluster_router)
app.include_router(report_router)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "HR Analytics Platform API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
