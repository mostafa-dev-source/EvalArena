# Enforces authenticated access, role checks, and Redis request limits.

import logging
from functools import lru_cache

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from redis import Redis, RedisError
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from evalarena.api.security import AuthUnavailable, authenticate, digest, settings
from evalarena.api.security_context import Principal, principal_context
from evalarena.database.connection import DatabaseConfigurationError

logger = logging.getLogger(__name__)
PUBLIC_AUTH = frozenset(
    f"/api/v1/auth/{name}" for name in ("login", "register", "refresh", "logout", "options", "brand")
)
AUTH_LIMIT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return count
"""


@lru_cache(maxsize=4)
def redis_client(url: str) -> Redis:
    return Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)


def rate_allowed(bucket: str, identity: str, limit: int) -> bool:
    key = f"evalarena:rate:{bucket}:{digest(identity)}"
    return int(redis_client(settings().auth_redis_url).eval(AUTH_LIMIT, 1, key, 60)) <= limit


def denied(status: int, message: str, **headers: str) -> JSONResponse:
    return JSONResponse({"detail": message}, status_code=status, headers=headers)


async def authorize_request(request: Request, call_next):
    path = request.url.path.rstrip("/")
    if not path.startswith("/api/v1/") or request.method == "OPTIONS":
        return await call_next(request)
    principal = None
    try:
        if path in PUBLIC_AUTH:
            if request.method == "POST":
                origin = request.headers.get("origin")
                if origin and origin not in [str(request.base_url).rstrip("/"), *settings().origins]:
                    return denied(403, "Origin not permitted")
                host = request.client.host if request.client else "unknown"
                if not await run_in_threadpool(
                    rate_allowed, "auth", host, settings().auth_login_rate_limit
                ):
                    return denied(429, "Too many requests", **{"Retry-After": "60"})
        else:
            supplied_key = request.headers.get("x-api-key", "")
            if supplied_key:
                host = request.client.host if request.client else "unknown"
                if not await run_in_threadpool(rate_allowed, "key", host, settings().auth_rate_limit):
                    return denied(429, "Too many requests", **{"Retry-After": "60"})
            principal = await run_in_threadpool(
                authenticate,
                request.headers.get("authorization", ""),
                request.headers.get("x-api-key", ""),
            )
            if principal is None:
                return denied(401, "Authentication required", **{"WWW-Authenticate": "Bearer"})
            if not await run_in_threadpool(
                rate_allowed, "api", str(principal.id), settings().auth_rate_limit
            ):
                return denied(429, "Too many requests", **{"Retry-After": "60"})
    except (AuthUnavailable, RedisError, SQLAlchemyError, DatabaseConfigurationError) as error:
        logger.warning("API access checks unavailable", extra={"error_type": type(error).__name__})
        return denied(503, "Authentication service unavailable")

    if principal is not None:
        writing = request.method not in {"GET", "HEAD"}
        account_route = path.startswith("/api/v1/auth/")
        admin_only = path.startswith("/api/v1/admin/") or path == "/api/v1/rag/index"
        if (admin_only and principal.role != "admin") or (
            writing and principal.role == "viewer" and not account_route
        ):
            logger.warning("API permission denied", extra={"actor_id": str(principal.id)})
            return denied(403, "Permission denied")

    token = principal_context.set(principal)
    try:
        return await call_next(request)
    finally:
        principal_context.reset(token)


def interactive_user() -> Principal:
    principal = principal_context.get()
    if principal is None or principal.via_key:
        raise HTTPException(403, "An interactive session is required")
    return principal
