"""登录接口与角色依赖。

会话令牌放在 ``Authorization: Bearer <token>`` 里。为什么不用 Cookie：
前端是独立构建的 SPA，跨源调用的场景更多，Header 比 Cookie 少一层 CSRF 讨论；
令牌存在浏览器 ``localStorage``，退出登录时服务端删除对应记录。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from medvlm.auth import AuthError, AuthStore, User

SESSION_TTL_HOURS = 12.0


def _store(request: Request) -> AuthStore:
    return AuthStore.from_settings(request.app.state.settings)


def _bearer_token(request: Request) -> str:
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    # <img> 标签带不了请求头，图片接口允许 ?token=…（同源短链路）
    return (request.query_params.get("token") or "").strip()


def current_user(request: Request) -> User:
    """登录用户；``auth.enabled=False`` 时返回匿名医生（本地脚本与旧测试用）。"""

    settings = request.app.state.settings
    if not settings.auth.enabled:
        return User(uid=0, username="anonymous", role="doctor", display_name="本地模式")
    token = _bearer_token(request)
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "请先登录")
    with _store(request) as store:
        user = store.user_for_token(token)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "登录已过期，请重新登录")
    return user


def require_doctor(user: User = Depends(current_user)) -> User:
    if user.role != "doctor":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "这个操作需要医生账号")
    return user


def require_patient(user: User = Depends(current_user)) -> User:
    if user.role != "patient" and user.uid != 0:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "这个操作需要患者账号")
    return user


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=6, max_length=128)
    role: str = "patient"
    display_name: str = Field(default="", max_length=64)
    invite_code: str = ""


def create_auth_router(settings) -> APIRouter:
    router = APIRouter(prefix="/api/auth", tags=["auth"])

    @router.post("/login")
    def login(payload: LoginRequest, request: Request) -> dict:
        with _store(request) as store:
            user = store.authenticate(payload.username, payload.password)
            if user is None:
                raise HTTPException(status.HTTP_401_UNAUTHORIZED, "用户名或密码不正确")
            token = store.issue_token(user, ttl_hours=settings.auth.token_ttl_hours)
        return {
            "token": token,
            "expires_in_hours": settings.auth.token_ttl_hours,
            "user": user.to_dict(),
        }

    @router.post("/register")
    def register(payload: RegisterRequest, request: Request) -> dict:
        role = payload.role
        if role not in {"doctor", "patient"}:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "角色只能是 doctor 或 patient")
        if role == "doctor" and payload.invite_code != settings.auth.doctor_invite_code:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "医生注册需要邀请码")
        with _store(request) as store:
            try:
                user = store.create_user(
                    payload.username, payload.password, role=role, display_name=payload.display_name
                )
            except AuthError as exc:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
        return {"user": user.to_dict()}

    @router.get("/me")
    def me(user: User = Depends(current_user)) -> dict:
        return {"user": user.to_dict()}

    @router.post("/logout")
    def logout(request: Request, user: User = Depends(current_user)) -> dict:
        token = _bearer_token(request)
        if token:
            with _store(request) as store:
                store.revoke(token)
        return {"ok": True}

    return router


__all__ = ["create_auth_router", "current_user", "require_doctor", "require_patient"]
