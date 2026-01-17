# app/backend/authentication/deps.py
from __future__ import annotations
from typing import Annotated
from fastapi import Depends, HTTPException, status
from jose import JWTError
from .auth import oauth2_scheme, decode_access_token, TokenData
from db.database import get_db, get_user_by_email, UserInDB
from motor.motor_asyncio import AsyncIOMotorDatabase


async def get_current_token_data(
    token: str = Depends(oauth2_scheme),
) -> TokenData:
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        _, token_data = decode_access_token(token)
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not token_data.email or not token_data.user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return token_data


# Combines JWT validation with DB lookup to get the full user object.
async def get_current_user(
    db_connection: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
    token_data: Annotated[TokenData, Depends(get_current_token_data)],
) -> UserInDB:
    user = await get_user_by_email(db_connection, token_data.email)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user


async def require_admin(
    current_user: Annotated[UserInDB, Depends(get_current_user)],
) -> UserInDB:
    role = str(getattr(current_user, "role", "") or "").lower()
    if role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )
    return current_user
