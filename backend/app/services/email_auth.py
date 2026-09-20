"""Local OTP identity store and Gmail SMTP delivery for LedgerLens."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import hashlib
import hmac
import os
import secrets
import smtplib
import threading
from typing import Any, Optional

from backend.app.config import load_local_environment
from backend.app.storage.database import connect, initialize_database


load_local_environment()

OTP_LIFETIME_MINUTES = 10
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_INTERVAL_SECONDS = 60
SESSION_LIFETIME_HOURS = 24


class EmailAuthStore:
    """Thread-safe local identity store with SQLite-backed users and sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._users: dict[str, dict[str, str]] = {}
        self._challenges: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, dict[str, str]] = {}
        self._pepper = os.getenv("LEDGERLENS_OTP_PEPPER") or secrets.token_urlsafe(32)
        initialize_database()
        with connect() as connection:
            for row in connection.execute("SELECT email, name, created_at FROM users"):
                self._users[row["email"]] = dict(row)
            now = self._now().isoformat()
            for row in connection.execute("SELECT token_hash, email, created_at, expires_at FROM auth_sessions WHERE expires_at > ?", (now,)):
                self._sessions[row["token_hash"]] = {"email": row["email"], "created_at": row["created_at"], "expires_at": row["expires_at"]}

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _hash_code(self, code: str) -> str:
        return hashlib.sha256(f"{code}:{self._pepper}".encode("utf-8")).hexdigest()

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def create_challenge(self, email: str, name: Optional[str], purpose: str) -> str:
        """Create a rate-limited one-time code and retain only its hash."""
        now = self._now()
        with self._lock:
            previous = self._challenges.get(email)
            if previous and (now - previous["sent_at"]).total_seconds() < OTP_RESEND_INTERVAL_SECONDS:
                raise ValueError("Please wait one minute before requesting another code.")
            if purpose == "signup" and email in self._users:
                raise ValueError("An account already exists for this email. Please use login.")
            if purpose == "login" and email not in self._users:
                # Do not expose registration state to the caller; no code is sent.
                return ""
            code = f"{secrets.randbelow(1_000_000):06d}"
            self._challenges[email] = {
                "code_hash": self._hash_code(code),
                "expires_at": now + timedelta(minutes=OTP_LIFETIME_MINUTES),
                "sent_at": now,
                "attempts": 0,
                "name": name,
                "purpose": purpose,
            }
            return code

    def verify_challenge(self, email: str, code: str) -> tuple[str, dict[str, str]]:
        """Verify an OTP once and issue an opaque session token."""
        now = self._now()
        with self._lock:
            challenge = self._challenges.get(email)
            if not challenge or challenge["expires_at"] < now:
                self._challenges.pop(email, None)
                raise ValueError("This code has expired. Request a new one.")
            if challenge["attempts"] >= OTP_MAX_ATTEMPTS:
                self._challenges.pop(email, None)
                raise ValueError("Too many incorrect attempts. Request a new code.")
            challenge["attempts"] += 1
            if not hmac.compare_digest(challenge["code_hash"], self._hash_code(code)):
                raise ValueError("That code is incorrect.")
            if challenge["purpose"] == "signup":
                self._users[email] = {
                    "name": str(challenge["name"]),
                    "email": email,
                    "created_at": now.isoformat(),
                }
                with connect() as connection:
                    connection.execute(
                        "INSERT OR REPLACE INTO users(email, name, created_at) VALUES (?, ?, ?)",
                        (email, self._users[email]["name"], self._users[email]["created_at"]),
                    )
            user = self._users.get(email)
            if not user:
                raise ValueError("Account verification could not be completed.")
            self._challenges.pop(email, None)
            token = secrets.token_urlsafe(32)
            expires_at = (now + timedelta(hours=SESSION_LIFETIME_HOURS)).isoformat()
            token_hash = self._hash_token(token)
            self._sessions[token_hash] = {"email": email, "created_at": now.isoformat(), "expires_at": expires_at}
            with connect() as connection:
                connection.execute(
                    "INSERT OR REPLACE INTO auth_sessions(token_hash, email, created_at, expires_at) VALUES (?, ?, ?, ?)",
                    (token_hash, email, now.isoformat(), expires_at),
                )
            return token, dict(user)

    def get_user(self, token: Optional[str]) -> Optional[dict[str, str]]:
        if not token:
            return None
        with self._lock:
            token_hash = self._hash_token(token)
            session = self._sessions.get(token_hash)
            if not session:
                with connect() as connection:
                    row = connection.execute("SELECT token_hash, email, created_at, expires_at FROM auth_sessions WHERE token_hash = ? AND expires_at > ?", (token_hash, self._now().isoformat())).fetchone()
                if row:
                    session = {"email": row["email"], "created_at": row["created_at"], "expires_at": row["expires_at"]}
                    self._sessions[token_hash] = session
            if not session:
                return None
            user = self._users.get(session["email"])
            if not user:
                with connect() as connection:
                    row = connection.execute(
                        "SELECT email, name, created_at FROM users WHERE email = ?",
                        (session["email"],),
                    ).fetchone()
                if row:
                    user = dict(row)
                    self._users[user["email"]] = user
            return dict(user) if user else None

    def discard_challenge(self, email: str) -> None:
        """Discard an unsent or no-longer-needed code challenge."""
        with self._lock:
            self._challenges.pop(email, None)

    def delete_session(self, token: Optional[str]) -> None:
        if token:
            with self._lock:
                token_hash = self._hash_token(token)
                self._sessions.pop(token_hash, None)
                with connect() as connection:
                    connection.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))

    def reset(self) -> None:
        with self._lock:
            self._users.clear()
            self._challenges.clear()
            self._sessions.clear()
            with connect() as connection:
                connection.execute("DELETE FROM auth_sessions")


AUTH_STORE = EmailAuthStore()


def smtp_is_configured() -> bool:
    return bool(os.getenv("LEDGERLENS_SMTP_PASSWORD"))


def send_otp_email(recipient: str, code: str) -> None:
    """Send a short-lived OTP using Gmail SMTP with a per-account app password."""
    password = os.getenv("LEDGERLENS_SMTP_PASSWORD")
    sender = os.getenv("LEDGERLENS_SMTP_EMAIL", "ledgerlens@vardh.me")
    login_email = os.getenv("LEDGERLENS_SMTP_LOGIN_EMAIL", sender)
    if not password:
        raise RuntimeError("Email delivery is not configured. Set LEDGERLENS_SMTP_PASSWORD on the API server.")

    message = EmailMessage()
    message["Subject"] = "Your LedgerLens verification code"
    message["From"] = f"LedgerLens <{sender}>"
    message["To"] = recipient
    message.set_content(
        f"Your LedgerLens verification code is: {code}\n\n"
        f"It expires in {OTP_LIFETIME_MINUTES} minutes. If you did not request it, you can ignore this email."
    )
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as smtp:
        smtp.login(login_email, password)
        smtp.send_message(message)
