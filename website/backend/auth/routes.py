# auth/routes.py
from fastapi import APIRouter, HTTPException, Response, Request, status
from auth.schemas import SignupSchema, LoginSchema, UserOut
from auth.utils import hash_password, verify_password, create_access_token, create_refresh_token, decode_token, ACCESS_MIN, REFRESH_DAYS
from db import users_coll
from bson import ObjectId
from datetime import datetime
from typing import Optional
from fastapi import Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from auth.utils import decode_token
import hashlib
import os
from jose import jwt, JWTError
from auth.utils import create_access_token, JWT_SECRET, ALGORITHM

from fastapi.responses import JSONResponse

import traceback


router = APIRouter(prefix="/api/auth", tags=["auth"])


security = HTTPBearer(auto_error=False)


@router.get("/_env")
def auth_env():
    secret = os.getenv("JWT_SECRET", "")
    return {
        "env_loaded": bool(secret),
        "jwt_secret_len": len(secret),
        "jwt_secret_sha1": hashlib.sha1(secret.encode()).hexdigest() if secret else None,
        "now_utc": int(datetime.utcnow().timestamp())
    }

@router.get("/_selftest")
def auth_selftest():
    info = {
        "env_loaded": bool(os.getenv("JWT_SECRET")),
        "jwt_secret_len": len(os.getenv("JWT_SECRET") or ""),
        "now_utc": int(datetime.utcnow().timestamp()),
    }
    tok = create_access_token("selftest")
    info["issued_token_sample"] = tok.split(".")[0][:10] + "..."

    try:
        payload = jwt.decode(
            tok,
            JWT_SECRET,
            algorithms=[ALGORITHM],
            options={"verify_aud": False}   # we don't set 'aud'
        )
        info["issue_and_decode_ok"] = True
        info["decoded_payload"] = payload
    except JWTError as e:
        info["issue_and_decode_ok"] = False
        info["decoded_payload"] = None
        info["decode_error"] = repr(e)     # <<— this tells us the cause
    return info

@router.get("/debug-token")
def debug_token(creds: HTTPAuthorizationCredentials = Depends(security)):
    if not creds or not creds.credentials:
        raise HTTPException(403, "Not authenticated")
    payload = decode_token(creds.credentials)
    if not payload:
        raise HTTPException(401, "Invalid or expired token")
    return {"ok": True, "payload": payload}


@router.post("/signup", status_code=status.HTTP_201_CREATED, response_model=UserOut)
async def signup(data: SignupSchema):
    existing = await users_coll.find_one({"email": data.email})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    hashed = hash_password(data.password)
    doc = {
        "email": data.email,
        "username": data.username,
        "password_hash": hashed,
        "is_active": True,
        "is_verified": False,
        "created_at": datetime.utcnow()
    }
    res = await users_coll.insert_one(doc)
    user = await users_coll.find_one({"_id": res.inserted_id})
    return {"id": str(user["_id"]), "email": user["email"], "username": user.get("username")}

@router.post("/login")
async def login(data: LoginSchema, response: Response):
    user = await users_coll.find_one({"email": data.email})
    if not user or not verify_password(data.password, user.get("password_hash","")):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    uid = str(user["_id"])
    access = create_access_token(uid)
    refresh = create_refresh_token(uid)

    # Keep cookies (optional if you still want cookie auth)
    response.set_cookie(key="access_token", value=access, httponly=True, samesite="lax",
                        max_age=int(ACCESS_MIN*60), path="/")
    response.set_cookie(key="refresh_token", value=refresh, httponly=True, samesite="lax",
                        max_age=int(REFRESH_DAYS*24*3600), path="/")

    # 👉 Return the access token so the React app can store it for Bearer auth
    return {
        "user": {"id": uid, "email": user["email"], "username": user.get("username")},
        "access_token": access,
        "token_type": "bearer"
    }

@router.get("/me", response_model=UserOut)
async def me(request: Request):
    token: Optional[str] = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    payload = decode_token(token)
    if not payload or payload.get("type") != "access":
        raise HTTPException(status_code=401, detail="Invalid token")
    uid = payload.get("sub")
    try:
        user = await users_coll.find_one({"_id": ObjectId(uid)})
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid user id in token")
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"id": str(user["_id"]), "email": user["email"], "username": user.get("username")}

@router.post("/refresh")
async def refresh(request: Request, response: Response):
    token: Optional[str] = request.cookies.get("refresh_token")
    if not token:
        raise HTTPException(status_code=401, detail="No refresh token")
    payload = decode_token(token)
    if not payload or payload.get("type") != "refresh":
        raise HTTPException(status_code=401, detail="Invalid refresh token")
    uid = payload.get("sub")
    new_access = create_access_token(uid)
    response.set_cookie(key="access_token", value=new_access, httponly=True, samesite="lax", max_age=int(ACCESS_MIN*60), path="/")
    return {"ok": True}

@router.post("/logout")
async def logout(response: Response):
    response.delete_cookie("access_token", path="/")
    response.delete_cookie("refresh_token", path="/")
    return {"ok": True}


