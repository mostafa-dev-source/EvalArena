# Validates credentials and manages passwords and revocable authenticated sessions.

from datetime import UTC, datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from secrets import token_urlsafe
from uuid import UUID, uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from evalarena.api.security_context import Principal
from evalarena.database.connection import session_scope
from evalarena.database.models.auth import ApiKey, AuditEvent, RefreshSession, User

ISSUER = "evalarena"
AUDIENCE = "evalarena-api"
passwords = PasswordHasher()


class SecuritySettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    auth_signing_key: SecretStr | None = None
    auth_access_seconds: int = Field(default=900, ge=30, le=1800)
    auth_refresh_hours: int = Field(default=168, ge=1, le=720)
    auth_cookie_secure: bool = True
    auth_registration_enabled: bool = False
    auth_cors_origins: str = ""
    auth_rate_limit: int = Field(default=180, ge=1)
    auth_login_rate_limit: int = Field(default=12, ge=1)
    auth_redis_url: str = "redis://127.0.0.1:6379/2"

    @property
    def origins(self) -> list[str]:
        return [
            origin.strip().rstrip("/")
            for origin in self.auth_cors_origins.split(",")
            if origin.strip().startswith(("https://", "http://")) and "*" not in origin
        ]


class AuthUnavailable(RuntimeError):
    """Authentication is unavailable because server configuration is incomplete."""


@lru_cache(maxsize=1)
def settings() -> SecuritySettings:
    return SecuritySettings()


def signing_key() -> str:
    key = settings().auth_signing_key
    if key is None or len(key.get_secret_value().encode()) < 32:
        raise AuthUnavailable("Authentication is unavailable")
    return key.get_secret_value()


def utcnow() -> datetime:
    return datetime.now(UTC)


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def audit(session: Session, action: str, actor: UUID | None = None, target: UUID | None = None) -> None:
    session.add(AuditEvent(action=action, actor_id=actor, target_id=target))


@lru_cache(maxsize=1)
def dummy_password_hash() -> str:
    return passwords.hash(token_urlsafe(40))


def verify_password(encoded: str, supplied: str) -> bool:
    try:
        return passwords.verify(encoded, supplied)
    except (InvalidHashError, VerificationError):
        return False


def create_user(email: str, password: str, role: str = "viewer") -> User:
    encoded = passwords.hash(password)
    with session_scope() as session:
        user = User(email=email, password_hash=encoded, role=role)
        session.add(user)
        session.flush()
        audit(session, "account.created", user.id)
        return user


def issue_access(user_id: UUID, family: UUID) -> str:
    now = utcnow()
    return jwt.encode(
        {
            "sub": str(user_id),
            "sid": str(family),
            "jti": str(uuid4()),
            "iat": now,
            "exp": now + timedelta(seconds=settings().auth_access_seconds),
            "iss": ISSUER,
            "aud": AUDIENCE,
        },
        signing_key(),
        algorithm="HS256",
    )


def issue_refresh(session: Session, user_id: UUID, family: UUID, expiry: datetime) -> str:
    token = token_urlsafe(48)
    session.add(
        RefreshSession(token_hash=digest(token), user_id=user_id, family_id=family, expires_at=expiry)
    )
    return token


def login(email: str, supplied_password: str) -> tuple[str, str] | None:
    signing_key()
    with session_scope() as session:
        observed = session.scalar(select(User).where(User.email == email))
    encoded = observed.password_hash if observed else dummy_password_hash()
    verified = verify_password(encoded, supplied_password)
    with session_scope() as session:
        user = session.get(User, observed.id, with_for_update=True) if observed else None
        if not verified or user is None or not user.active or user.password_hash != encoded:
            audit(session, "login.denied", user.id if user else None)
            return None
        family = uuid4()
        expiry = utcnow() + timedelta(hours=settings().auth_refresh_hours)
        refresh = issue_refresh(session, user.id, family, expiry)
        if passwords.check_needs_rehash(encoded):
            user.password_hash = passwords.hash(supplied_password)
        audit(session, "login.accepted", user.id)
        return issue_access(user.id, family), refresh


def revoke_family(session: Session, family: UUID) -> None:
    session.execute(
        update(RefreshSession)
        .where(
            RefreshSession.family_id == family,
            RefreshSession.revoked_at.is_(None),
        )
        .values(revoked_at=utcnow())
    )


def revoke_user_access(session: Session, user_id: UUID) -> None:
    now = utcnow()
    session.execute(
        update(RefreshSession)
        .where(
            RefreshSession.user_id == user_id,
            RefreshSession.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )
    session.execute(
        update(ApiKey)
        .where(
            ApiKey.user_id == user_id,
            ApiKey.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )


def replace_password(user_id: UUID, current: str, replacement: str) -> bool:
    with session_scope() as session:
        user = session.get(User, user_id, with_for_update=True)
        if user is None or not user.active or not verify_password(user.password_hash, current):
            audit(session, "password.change_denied", user_id)
            return False
        user.password_hash = passwords.hash(replacement)
        revoke_user_access(session, user_id)
        audit(session, "password.changed", user_id)
        return True


def rotate(raw: str, *, logout: bool = False) -> tuple[str, str] | None:
    if not logout:
        signing_key()
    with session_scope() as session:
        old = session.get(RefreshSession, digest(raw))
        if old is None:
            return None
        user = session.get(User, old.user_id, with_for_update=True)
        session.refresh(old)
        now = utcnow()
        if logout or old.used_at is not None:
            revoke_family(session, old.family_id)
            audit(session, "logout" if logout else "refresh.reuse", old.user_id)
            return None
        if old.revoked_at or old.expires_at <= now or user is None or not user.active:
            return None
        old.used_at = now
        new = issue_refresh(session, old.user_id, old.family_id, old.expires_at)
        return issue_access(old.user_id, old.family_id), new


def session_identity(user_id: UUID, family: UUID) -> Principal | None:
    with session_scope() as session:
        user = session.scalar(
            select(User)
            .join(RefreshSession, RefreshSession.user_id == User.id)
            .where(
                User.id == user_id,
                User.active.is_(True),
                RefreshSession.family_id == family,
                RefreshSession.expires_at > utcnow(),
                RefreshSession.revoked_at.is_(None),
                RefreshSession.used_at.is_(None),
            )
        )
        return Principal(user.id, user.role) if user else None


def authenticate(authorization: str, api_key: str) -> Principal | None:
    if (
        authorization
        and not api_key
        and authorization.startswith("Bearer ")
        and len(authorization) <= 2048
    ):
        try:
            claims = jwt.decode(
                authorization[7:],
                signing_key(),
                algorithms=["HS256"],
                audience=AUDIENCE,
                issuer=ISSUER,
                options={"require": ["sub", "sid", "exp", "iat", "jti"]},
            )
            return session_identity(UUID(claims["sub"]), UUID(claims["sid"]))
        except (jwt.InvalidTokenError, ValueError, TypeError, AttributeError):
            return None
    if api_key.startswith("ea_") and len(api_key) == 67 and not authorization:
        with session_scope() as session:
            user = session.scalar(
                select(User)
                .join(ApiKey, ApiKey.user_id == User.id)
                .where(
                    ApiKey.token_hash == digest(api_key),
                    ApiKey.revoked_at.is_(None),
                    ApiKey.expires_at > utcnow(),
                    User.active.is_(True),
                )
            )
            if user:
                return Principal(
                    user.id, "engineer" if user.role == "admin" else user.role, via_key=True
                )
    return None
