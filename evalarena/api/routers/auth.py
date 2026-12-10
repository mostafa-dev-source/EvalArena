# Provides account, session, API key, and administrator endpoints.

import re
from datetime import timedelta
from secrets import token_hex
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Cookie, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError

from evalarena.api import security
from evalarena.api.access import interactive_user
from evalarena.database.connection import session_scope
from evalarena.database.models.auth import ApiKey, AuditEvent, PlatformSetting, User

router = APIRouter(prefix="/api/v1", tags=["Accounts"])
COOKIE = "evalarena_refresh"
COOKIE_PATH = "/api/v1/auth"
Role = Literal["admin", "engineer", "viewer"]


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    email: str = Field(min_length=3, max_length=254)
    password: SecretStr = Field(min_length=12, max_length=256)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
            raise ValueError("Invalid email address")
        return normalized


class RoleChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Role
    active: bool


class KeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80, pattern=r"^[\w .-]+$")
    expires_days: int = Field(default=30, ge=1, le=90)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    current_password: SecretStr = Field(min_length=12, max_length=256)
    new_password: SecretStr = Field(min_length=12, max_length=256)


class RegistrationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    registration_enabled: bool


def registration_enabled() -> bool:
    with session_scope() as session:
        policy = session.get(PlatformSetting, "registration_enabled")
        return policy.enabled if policy else security.settings().auth_registration_enabled


def user_data(user: User) -> dict:
    return {"id": user.id, "email": user.email, "role": user.role, "active": user.active}


def key_data(key: ApiKey) -> dict:
    return {
        "id": key.id,
        "name": key.name,
        "created_at": key.created_at,
        "expires_at": key.expires_at,
        "revoked_at": key.revoked_at,
    }


def send_tokens(response: Response, tokens: tuple[str, str]) -> dict:
    access, refresh = tokens
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        COOKIE,
        refresh,
        httponly=True,
        secure=security.settings().auth_cookie_secure,
        samesite="strict",
        path=COOKIE_PATH,
        max_age=security.settings().auth_refresh_hours * 3600,
    )
    return {
        "access_token": access,
        "token_type": "bearer",
        "expires_in": security.settings().auth_access_seconds,
    }


@router.get("/auth/options", response_model=RegistrationPolicy)
def auth_options() -> dict:
    return {"registration_enabled": registration_enabled()}


@router.post("/auth/register", status_code=201)
def register(payload: Credentials) -> dict:
    if not registration_enabled():
        raise HTTPException(403, "Registration is disabled")
    try:
        user = security.create_user(payload.email, payload.password.get_secret_value())
    except IntegrityError:
        raise HTTPException(409, "Account could not be created") from None
    return user_data(user)


@router.post("/auth/login")
def login(payload: Credentials, response: Response) -> dict:
    tokens = security.login(payload.email, payload.password.get_secret_value())
    if tokens is None:
        raise HTTPException(401, "Invalid credentials")
    return send_tokens(response, tokens)


@router.post("/auth/refresh")
def refresh(
    response: Response, token: Annotated[str | None, Cookie(alias=COOKIE, max_length=128)] = None
) -> dict:
    tokens = security.rotate(token) if token else None
    if tokens is None:
        raise HTTPException(401, "Session is invalid or expired")
    return send_tokens(response, tokens)


@router.post("/auth/logout", status_code=204)
def logout(
    response: Response, token: Annotated[str | None, Cookie(alias=COOKIE, max_length=128)] = None
) -> None:
    if token:
        security.rotate(token, logout=True)
    response.delete_cookie(
        COOKIE,
        path=COOKIE_PATH,
        secure=security.settings().auth_cookie_secure,
        httponly=True,
        samesite="strict",
    )


@router.get("/auth/me")
def account() -> dict:
    principal = interactive_user()
    with session_scope() as session:
        user = session.get(User, principal.id)
        if user is None:
            raise HTTPException(401, "Session unavailable")
        return user_data(user)


@router.get("/auth/api-keys")
def list_keys() -> list[dict]:
    principal = interactive_user()
    with session_scope() as session:
        keys = session.scalars(
            select(ApiKey)
            .where(ApiKey.user_id == principal.id)
            .order_by(ApiKey.created_at.desc())
            .limit(100)
        )
        return [key_data(key) for key in keys]


@router.post("/auth/password", status_code=204)
def change_password(payload: PasswordChange, response: Response) -> None:
    principal = interactive_user()
    if not security.replace_password(
        principal.id,
        payload.current_password.get_secret_value(),
        payload.new_password.get_secret_value(),
    ):
        raise HTTPException(403, "Current password is incorrect")
    response.delete_cookie(
        COOKIE,
        path=COOKIE_PATH,
        secure=security.settings().auth_cookie_secure,
        httponly=True,
        samesite="strict",
    )


@router.post("/auth/api-keys", status_code=201)
def create_key(payload: KeyRequest, response: Response) -> dict:
    principal = interactive_user()
    raw = "ea_" + token_hex(32)
    with session_scope() as session:
        key = ApiKey(
            user_id=principal.id,
            name=payload.name,
            token_hash=security.digest(raw),
            expires_at=security.utcnow() + timedelta(days=payload.expires_days),
        )
        session.add(key)
        session.flush()
        security.audit(session, "key.created", principal.id, key.id)
        response.headers["Cache-Control"] = "no-store"
        return {**key_data(key), "key": raw}


@router.delete("/auth/api-keys/{key_id}", status_code=204)
def revoke_key(key_id: UUID) -> None:
    principal = interactive_user()
    with session_scope() as session:
        key = session.get(ApiKey, key_id, with_for_update=True)
        if key is None or key.user_id != principal.id:
            raise HTTPException(404, "Key not found")
        if key.revoked_at is None:
            key.revoked_at = security.utcnow()
            security.audit(session, "key.revoked", principal.id, key.id)


@router.get("/admin/users")
def users(offset: Annotated[int, Query(ge=0)] = 0) -> list[dict]:
    with session_scope() as session:
        return [
            user_data(user)
            for user in session.scalars(select(User).order_by(User.email).offset(offset).limit(100))
        ]


@router.patch("/admin/users/{user_id}")
def update_user(user_id: UUID, payload: RoleChange) -> dict:
    principal = interactive_user()
    if principal.id == user_id:
        raise HTTPException(409, "Administrators cannot change their own access")
    with session_scope() as session:
        # Serialize access edits and recheck the acting administrator inside the transaction.
        session.execute(text("SELECT pg_advisory_xact_lock(631064)"))
        actor = session.get(User, principal.id, with_for_update=True)
        if actor is None or not actor.active or actor.role != "admin":
            raise HTTPException(403, "Permission denied")
        user = session.get(User, user_id, with_for_update=True)
        if user is None:
            raise HTTPException(404, "User not found")
        user.role, user.active = payload.role, payload.active
        if not payload.active:
            security.revoke_user_access(session, user.id)
        security.audit(session, "account.access_updated", principal.id, user.id)
        return user_data(user)


@router.get("/admin/audit")
def list_audit() -> list[dict]:
    with session_scope() as session:
        events = session.scalars(select(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(100))
        return [
            {
                "id": event.id,
                "actor_id": event.actor_id,
                "action": event.action,
                "target_id": event.target_id,
                "created_at": event.created_at,
            }
            for event in events
        ]


@router.get("/admin/configuration")
def configuration() -> dict:
    configured = security.settings()
    return {
        "registration_enabled": registration_enabled(),
        "secure_cookies": configured.auth_cookie_secure,
        "access_seconds": configured.auth_access_seconds,
        "rate_limit": configured.auth_rate_limit,
    }


@router.patch("/admin/configuration", response_model=RegistrationPolicy)
def update_configuration(payload: RegistrationPolicy) -> dict:
    principal = interactive_user()
    with session_scope() as session:
        values = {"key": "registration_enabled", "enabled": payload.registration_enabled}
        command = (
            insert(PlatformSetting)
            .values(**values)
            .on_conflict_do_update(
                index_elements=[PlatformSetting.key],
                set_={"enabled": payload.registration_enabled},
            )
        )
        session.execute(command)
        security.audit(session, "registration.policy_updated", principal.id)
    return payload.model_dump()
