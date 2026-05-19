"""JWT middleware for protected routes."""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from jose import JWTError, jwt

from hr_analytics.config import settings


class JWTAuthMiddleware(BaseHTTPMiddleware):
    """Simple middleware-level JWT check for protected paths."""

    open_paths = {"/", "/docs", "/openapi.json", "/redoc", "/health", "/token"}

    async def dispatch(self, request: Request, call_next):
        if request.url.path in self.open_paths:
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"detail": "Missing bearer token"})

        token = auth_header.replace("Bearer ", "").strip()
        try:
            jwt.decode(token, settings.secret_key, algorithms=["HS256"])
        except JWTError:
            return JSONResponse(status_code=401, content={"detail": "Invalid token"})

        return await call_next(request)
