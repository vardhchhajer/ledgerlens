"""Passwordless email OTP sign-up, sign-in, session, and logout routes."""

import asyncio
import os
import re

from fastapi import APIRouter, HTTPException, Request, Response, status

from backend.app.models.schemas import AuthStartRequest, AuthVerifyRequest
from backend.app.config import load_local_environment
from backend.app.services.email_auth import AUTH_STORE, send_otp_email
from backend.app.storage.database import CURRENT_OWNER_EMAIL


router = APIRouter()
SESSION_COOKIE = "ledgerlens_session"
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
load_local_environment()


def _normalise_email(email: str) -> str:
    normalized = email.strip().lower()
    if not EMAIL_PATTERN.fullmatch(normalized):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Enter a valid email address.")
    return normalized


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        secure=os.getenv("LEDGERLENS_COOKIE_SECURE", "false").lower() == "true",
        samesite="lax",
        max_age=60 * 60 * 24,
        path="/",
    )


def require_authenticated_user(request: Request):
    """Protect audit-data APIs when the server opts into auth enforcement."""
    user = AUTH_STORE.get_user(request.cookies.get(SESSION_COOKIE))
    if os.getenv("LEDGERLENS_AUTH_REQUIRED", "false").lower() == "true" and not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in to access audit data.")
    request.state.current_user = user
    CURRENT_OWNER_EMAIL.set(user.get("email") if user else None)
    return user


async def _send_code(email: str, name: str | None, purpose: str) -> dict[str, str]:
    try:
        code = AUTH_STORE.create_challenge(email, name, purpose)
        if code:
            await asyncio.to_thread(send_otp_email, email, code)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception:
        # The challenge is deliberately not disclosed or returned on delivery failures.
        AUTH_STORE.discard_challenge(email)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="We could not send a verification email. Please try again shortly.")
    return {"message": "If the email can be used for this request, a verification code has been sent."}


@router.post("/auth/signup/start")
async def start_signup(payload: AuthStartRequest):
    name = (payload.name or "").strip()
    if len(name) < 2:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Enter your name to create an account.")
    return await _send_code(_normalise_email(payload.email), name, "signup")


@router.post("/auth/login/start")
async def start_login(payload: AuthStartRequest):
    return await _send_code(_normalise_email(payload.email), None, "login")


@router.post("/auth/verify")
async def verify_otp(payload: AuthVerifyRequest, response: Response):
    email = _normalise_email(payload.email)
    code = payload.code.strip()
    if not re.fullmatch(r"\d{6}", code):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Enter the six-digit verification code.")
    try:
        token, user = AUTH_STORE.verify_challenge(email, code)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    _set_session_cookie(response, token)
    return {"user": user}


@router.get("/auth/session")
async def auth_session(request: Request):
    return {
        "user": AUTH_STORE.get_user(request.cookies.get(SESSION_COOKIE)),
        "authentication_required": os.getenv("LEDGERLENS_AUTH_REQUIRED", "false").lower() == "true",
    }


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(request: Request, response: Response):
    AUTH_STORE.delete_session(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/")
