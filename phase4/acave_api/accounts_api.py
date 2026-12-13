"""Sign-in, accounts and personal API tokens over HTTP (the store and the role table are in
accounts.py, the check of every request in app.py's middleware).

The page signs in with a username and password and gets a session cookie (HttpOnly, SameSite=Strict: scripts on
other sites cannot send it); scripts use a personal API token. Every sign-in, refused or not, goes into the day
record with the name and the address, never the password.
"""

from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .accounts import COOKIE, ROLES, SESSION_S, Accounts, lan_address

TAG = "accounts"
TAG_DOC = {"name": TAG, "description": "Sign in (page), accounts (admin) and personal API tokens (any signed-in "
                                       "user). Accounts are off until the first admin is made."}


class LoginBody(BaseModel):
    username: str = Field(examples=["alice"])
    password: str = Field(examples=["a long passphrase"])


class NewUserBody(BaseModel):
    username: str = Field(examples=["bob"])
    password: str = Field(description="10-256 characters")
    role: str = Field("viewer", description=" | ".join(ROLES))


class FirstAdminBody(BaseModel):
    username: str
    password: str = Field(description="10-256 characters")


class RoleBody(BaseModel):
    role: str = Field(description=" | ".join(ROLES))


class ResetBody(BaseModel):
    password: str


class MyPasswordBody(BaseModel):
    old: str
    new: str


class TokenBody(BaseModel):
    name: str = Field(description="What uses it", examples=["nightly stats script"])
    expires_days: float | None = Field(None, description="Days until it stops working (none: never)", examples=[90])
    role: str = Field("", description="Narrower than your own role, e.g. viewer for a stats script ('' = yours)")


class UserView(BaseModel):
    username: str
    role: str
    created: float
    last_login: float = 0.0
    tokens: int = 0


class TokenView(BaseModel):
    id: str
    name: str
    created: float
    last_used: float = 0.0
    expires: float = Field(0.0, description="Unix time; 0 = never")
    role: str = ""


class NewTokenView(TokenView):
    token: str = Field(description="Shown this once only: copy it now", examples=["acv_..."])


class MeView(BaseModel):
    accounts: bool = Field(description="Accounts are on (a credential is needed)")
    signed_in: bool
    username: str = ""
    role: str = ""
    via: str = Field("", description="session | token | legacy | open")


def peer(request: Request) -> str:
    return request.client.host if request.client else ""


def routes(accounts: Accounts, record: Callable[..., Any], run: Callable) -> APIRouter:
    """``record(text, who, **details)``: the day record (activity); ``run``: app.py's _run."""
    r = APIRouter(tags=[TAG])

    def found(fn: Callable[[], Any], what: str) -> Callable[[], Any]:
        """A KeyError from the store as a 404 (run() would make any other error a 500)."""
        def go() -> Any:
            try:
                return fn()
            except KeyError:
                raise HTTPException(404, f"no such {what}") from None
        return go

    def ident(request: Request) -> dict:
        return getattr(request.state, "identity", None) or {}

    def me_user(request: Request) -> str:
        i = ident(request)
        if i.get("kind") not in ("session", "token"):
            raise HTTPException(400, "sign in with an account first (the shared password has no account of its own)")
        return i["user"]

    # ------------------------------------------------------------------ sign in
    @r.post("/api/auth/login", response_model=MeView, summary="Sign in (the page): sets the session cookie")
    async def login(body: LoginBody, request: Request, response: Response) -> Any:
        ip = peer(request)
        name = accounts._name(body.username)[:40]   # noqa: SLF001
        if not accounts.enabled:
            raise HTTPException(400, "there are no accounts yet: the page is open on the local network")
        wait = accounts.limiter.wait_s(name, ip)
        if wait > 0:
            record(f"sign-in refused for {name}: too many tries (wait {wait:.0f} s)", f"{name}? ({ip})")
            return JSONResponse({"detail": f"too many tries: wait {wait:.0f} s"}, status_code=429,
                                headers={"Retry-After": str(int(wait) + 1)})
        user = await run(lambda: accounts.verify(name, body.password))
        if user is None:
            accounts.limiter.fail(name, ip)
            record(f"sign-in refused for {name}: wrong username or password", f"{name}? ({ip})")
            raise HTTPException(401, "wrong username or password")
        accounts.limiter.success(name, ip)
        sid = await run(lambda: accounts.new_session(user, ip))
        role = accounts.users[user].get("role", "viewer")
        response.set_cookie(COOKIE, sid, max_age=SESSION_S, httponly=True, samesite="strict", path="/",
                            secure=request.url.scheme == "https")
        record(f"{user} signed in ({role})", user, ip=ip)
        return {"accounts": True, "signed_in": True, "username": user, "role": role, "via": "session"}

    @r.post("/api/auth/logout", summary="Sign out: ends this page session")
    async def logout(request: Request, response: Response) -> dict:
        sid = request.cookies.get(COOKIE, "")
        i = ident(request)
        if sid:
            await run(lambda: accounts.end_session(sid))
            if i.get("kind") == "session":
                record(f"{i['user']} signed out", i["user"])
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @r.get("/api/auth/me", response_model=MeView, summary="Who this request is (open to all: the page asks it first)")
    async def me(request: Request) -> dict:
        i = ident(request)
        return {"accounts": accounts.enabled, "signed_in": bool(i) and i.get("kind") != "open",
                "username": i.get("user", ""), "role": i.get("role", ""), "via": i.get("kind", "")}

    # ------------------------------------------------------------------ my own
    @r.post("/api/accounts/me/password", summary="Change my password (my other page sign-ins end)")
    async def my_password(body: MyPasswordBody, request: Request) -> dict:
        user = me_user(request)
        if await run(lambda: accounts.verify(user, body.old)) is None:
            record(f"{user}: password change refused (wrong current password)", user)
            raise HTTPException(403, "the current password is wrong")
        keep = request.cookies.get(COOKIE, "") if ident(request).get("kind") == "session" else ""
        await run(lambda: accounts.set_password(user, body.new, keep_session=keep))
        record(f"{user} changed their password", user)
        return {"ok": True}

    @r.get("/api/accounts/me/tokens", response_model=list[TokenView], summary="My API tokens (never the tokens themselves)")
    async def my_tokens(request: Request) -> list:
        return accounts.tokens(me_user(request))

    @r.post("/api/accounts/me/tokens", response_model=NewTokenView, summary="A new API token (shown once)")
    async def my_token_new(body: TokenBody, request: Request) -> dict:
        user = me_user(request)
        t = await run(lambda: accounts.new_token(user, body.name, body.expires_days, body.role))
        record(f"{user} made API token '{t['name']}'" + (f" ({t['role']})" if t["role"] else ""), user)
        return t

    @r.delete("/api/accounts/me/tokens/{tid}", summary="Revoke one of my API tokens (stops at once)")
    async def my_token_revoke(tid: str, request: Request) -> dict:
        user = me_user(request)
        await run(found(lambda: accounts.revoke_token(user, tid), "token"))
        record(f"{user} revoked an API token ({tid})", user)
        return {"ok": True}

    # ------------------------------------------------------------------ admin
    @r.post("/api/accounts/first", response_model=UserView,
            summary="The first admin (only while there is no account, only from the local network)")
    async def first_admin(body: FirstAdminBody, request: Request) -> dict:
        ip = peer(request)
        if not lan_address(ip):
            record(f"first admin refused: {ip} is not on the local network", f"? ({ip})")
            raise HTTPException(403, "the first admin is made from the observatory's own network")
        if accounts.enabled:
            raise HTTPException(409, "there is already an account: an admin adds the others")
        u = await run(lambda: accounts.create(body.username, body.password, "admin", first=True))
        record(f"first admin {u['username']} made: accounts are on", u["username"], ip=ip)
        return u

    @r.get("/api/accounts", response_model=list[UserView], summary="Every account (admin)")
    async def users_list() -> list:
        return accounts.list()

    @r.post("/api/accounts", response_model=UserView, summary="A new account (admin)")
    async def users_new(body: NewUserBody, request: Request) -> dict:
        u = await run(lambda: accounts.create(body.username, body.password, body.role))
        record(f"account {u['username']} made ({u['role']})", ident(request).get("user") or "admin")
        return u

    def _who(request: Request) -> str:
        return ident(request).get("user") or "admin"

    @r.delete("/api/accounts/{name}", summary="Remove an account, its tokens and sign-ins (admin)")
    async def users_delete(name: str, request: Request) -> dict:
        await run(found(lambda: accounts.delete(name), "user"))
        record(f"account {name} removed", _who(request))
        return {"ok": True}

    @r.post("/api/accounts/{name}/role", response_model=UserView, summary="Change an account's role (admin)")
    async def users_role(name: str, body: RoleBody, request: Request) -> dict:
        u = await run(found(lambda: accounts.set_role(name, body.role), "user"))
        record(f"account {name} is now {body.role}", _who(request))
        return u

    @r.post("/api/accounts/{name}/password", summary="Set an account's password (admin; its page sign-ins end)")
    async def users_password(name: str, body: ResetBody, request: Request) -> dict:
        await run(found(lambda: accounts.set_password(name, body.password), "user"))
        record(f"password of {name} reset", _who(request))
        return {"ok": True}

    return r
