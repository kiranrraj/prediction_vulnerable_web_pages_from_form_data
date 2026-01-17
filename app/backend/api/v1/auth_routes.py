# app/backend/api/v1/auth_routes.py
from __future__ import annotations
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from authentication.auth import (
    create_access_token,
    verify_password,
    get_password_hash,
    Token,
    ACCESS_TOKEN_EXPIRE_MINUTES,
)
from authentication.deps import get_current_user, TokenData
from db.database import (
    get_db,
    get_user_by_email,
    create_user,
    update_user_name,
    set_user_role,
    update_user_password,
    to_public_user,
    UserCreate,
    UserPublic,
    UserInDB,
    PyObjectId,
)
from pydantic import BaseModel, EmailStr, Field
from datetime import timedelta
from motor.motor_asyncio import AsyncIOMotorDatabase


# Pydantic Model for JSON Login
class LoginRequest(BaseModel):
    username: EmailStr = Field(..., alias="email")
    password: str


# Pydantic Models for Settings
class UserUpdatePayload(BaseModel):
    name: str = Field(..., min_length=1)


class PasswordChangePayload(BaseModel):
    current_password: str
    new_password: str = Field(min_length=6)


router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post(
    "/register", response_model=UserPublic, status_code=status.HTTP_201_CREATED
)
async def register(
    payload: UserCreate, db_connection: Annotated[AsyncIOMotorDatabase, Depends(get_db)]
):
    existing = await get_user_by_email(db_connection, payload.email)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered.",
        )
    user = await create_user(
        db_connection,
        email=payload.email,
        hashed_password=get_password_hash(payload.password),
        name=payload.name,
        role="standard",
    )
    return to_public_user(user)


# Token Generation
@router.post("/token", response_model=Token)
async def login_for_access_token(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    db_connection: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
):
    user = await get_user_by_email(db_connection, form.username)
    if not user or not verify_password(form.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        {
            "sub": user.email,
            "role": user.role,
            "user_id": str(user.id),
        },
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return {"access_token": access_token, "token_type": "bearer"}


# JSON Login
@router.post("/login")
async def login_json(
    payload: LoginRequest,
    db_connection: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
):
    user = await get_user_by_email(db_connection, payload.username)
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        data={"sub": user.email, "user_id": str(user.id), "role": user.role},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return {
        "token": access_token,
        "token_type": "bearer",
        "user": to_public_user(user),
    }


# Get Current User
@router.get("/me", response_model=UserPublic)
async def read_users_me(
    current_user: Annotated[UserInDB, Depends(get_current_user)],
):
    return to_public_user(current_user)


# Profile Update
@router.patch("/profile", response_model=UserPublic)
async def update_profile(
    payload: UserUpdatePayload,
    db_connection: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
    current_user: Annotated[UserInDB, Depends(get_current_user)],
):
    if not payload.name or len(payload.name.strip()) < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Name cannot be empty.",
        )

    updated_user = await update_user_name(current_user.id, payload.name)

    if not updated_user:
        raise HTTPException(status_code=404, detail="User not found during update.")

    return to_public_user(updated_user)


# Password Change
@router.post("/change-password", status_code=status.HTTP_204_NO_CONTENT)
async def change_password(
    payload: PasswordChangePayload,
    current_user: Annotated[UserInDB, Depends(get_current_user)],
):
    # 1. Verify current password
    if not verify_password(payload.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect current password.",
        )

    # 2. Check if new password is too short
    if len(payload.new_password) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be at least 6 characters long.",
        )

    # 3. Hash and update password
    new_hashed_password = get_password_hash(payload.new_password)
    updated = await update_user_password(current_user.id, new_hashed_password)

    if not updated:
        raise HTTPException(status_code=500, detail="Failed to update password.")
    return
