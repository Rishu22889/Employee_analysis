"""JWT auth utilities and routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from hr_analytics.api.schemas import TokenRequest, TokenResponse
from hr_analytics.config import settings


router = APIRouter(tags=["auth"])

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/token")


def _get_fake_users():
    """Lazy initialization of fake users to avoid bcrypt initialization issues."""
    return {
        settings.default_username: {
            "username": settings.default_username,
            "hashed_password": pwd_context.hash(settings.default_password),
        }
    }


FAKE_USERS = None


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def authenticate_user(username: str, password: str) -> bool:
    global FAKE_USERS
    if FAKE_USERS is None:
        FAKE_USERS = _get_fake_users()
    user = FAKE_USERS.get(username)
    if not user:
        return False
    return verify_password(password, user["hashed_password"])


def create_access_token(subject: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.token_expire_minutes)
    payload = {"sub": subject, "exp": expire}
    return jwt.encode(payload, settings.secret_key, algorithm="HS256")


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> str:
    global FAKE_USERS
    if FAKE_USERS is None:
        FAKE_USERS = _get_fake_users()
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
    )
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=["HS256"])
        username: str | None = payload.get("sub")
        if username is None or username not in FAKE_USERS:
            raise credentials_exception
        return username
    except JWTError as exc:
        raise credentials_exception from exc


@router.post("/token", response_model=TokenResponse)
def login_for_access_token(credentials: TokenRequest) -> TokenResponse:
    is_authenticated = authenticate_user(credentials.username, credentials.password)
    if not is_authenticated:
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    token = create_access_token(credentials.username)
    return TokenResponse(access_token=token)
