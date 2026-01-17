from __future__ import annotations

import os
from typing import Any, Optional, Annotated
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from bson import ObjectId
from motor.motor_asyncio import (
    AsyncIOMotorClient,
    AsyncIOMotorDatabase,
    AsyncIOMotorCollection,
)
from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    BeforeValidator,
    PlainSerializer,
    ConfigDict,
)
from dotenv import load_dotenv

# Load .env from app/backend/.env explicitly
BACKEND_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = BACKEND_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

_client: Optional[AsyncIOMotorClient] = None
_db: Optional[AsyncIOMotorDatabase] = None


def _mask_uri(uri: str) -> str:
    try:
        p = urlparse(uri)
        if p.username and p.password:
            netloc = p.netloc.replace(
                f"{p.username}:{p.password}@", f"{p.username}:***@"
            )
            return urlunparse(p._replace(netloc=netloc))
        return uri
    except Exception:
        return "<invalid-uri>"


def _get_settings() -> dict:
    database_name = (
        os.getenv("DATABASE_NAME") or os.getenv("MONGO_DB") or "vulnerability_db"
    )

    mongo_uri = os.getenv("MONGO_URI", "").strip()
    if not mongo_uri:
        raise RuntimeError("MONGO_URI is missing in .env")

    # IMPORTANT: do NOT rewrite/normalize the URI.
    # Use exactly what works in NoSQLBooster.
    return {"DATABASE_NAME": database_name, "MONGO_URI": mongo_uri}


async def connect_to_mongo() -> None:
    global _client, _db
    settings = _get_settings()

    mongo_uri = settings["MONGO_URI"]
    db_name = settings["DATABASE_NAME"]

    print(f"[DB] Loaded .env from: {ENV_PATH}")
    print(f"[DB] DATABASE_NAME={db_name}")
    print(f"[DB] Using MONGO_URI={_mask_uri(mongo_uri)}")

    # Try both mechanisms (GUI tools often succeed with SHA-1)
    attempts = [
        ("SCRAM-SHA-1", mongo_uri),
        ("SCRAM-SHA-256", mongo_uri),
    ]

    last_error: Exception | None = None

    for mech, uri in attempts:
        try:
            print(f"[DB] Trying authMechanism={mech}")

            _client = AsyncIOMotorClient(
                uri,
                serverSelectionTimeoutMS=5000,
                authMechanism=mech,
            )

            # 1) Basic server connectivity (no DB permissions yet)
            await _client.admin.command("ping")

            # 2) Select requested DB and check permissions
            test_db = _client[db_name]
            await test_db.command("ping")

            _db = test_db

            # Ensure indexes
            await _db["users"].create_index("email", unique=True)

            print(f"[DB] MongoDB connection successful with {mech}. Using '{db_name}'.")
            return

        except Exception as e:
            last_error = e
            try:
                if _client:
                    _client.close()
            except Exception:
                pass
            _client = None
            _db = None
            print(f"[DB] Attempt failed ({mech}): {e}")

    print(f"[DB] MongoDB connection failed after all attempts: {last_error}")
    raise last_error


async def close_mongo_connection() -> None:
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None
        print("[DB] MongoDB connection closed.")


def get_db() -> AsyncIOMotorDatabase:
    if _db is None:
        raise RuntimeError("Database not connected. Did you call connect_to_mongo()?")
    return _db


def users_col() -> AsyncIOMotorCollection:
    return get_db()["users"]


def _validate_object_id(v: Any) -> ObjectId:
    if isinstance(v, ObjectId):
        return v
    if not isinstance(v, str):
        raise ValueError("ObjectId must be a string")
    if not ObjectId.is_valid(v):
        raise ValueError("Invalid ObjectId string")
    return ObjectId(v)


PyObjectId = Annotated[
    ObjectId,
    BeforeValidator(_validate_object_id),
    PlainSerializer(lambda v: str(v), return_type=str),
]


class UserInDB(BaseModel):
    id: PyObjectId = Field(default_factory=ObjectId, alias="_id")
    email: EmailStr
    hashed_password: str
    name: str
    role: str = "standard"

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str},
    )


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6)
    name: str


class UserPublic(BaseModel):
    id: PyObjectId = Field(alias="_id")
    email: EmailStr
    name: str
    role: str

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str},
    )


async def get_user_by_email(db: AsyncIOMotorDatabase, email: str) -> Optional[UserInDB]:
    doc = await db["users"].find_one({"email": email})
    return UserInDB.model_validate(doc) if doc else None


async def get_user_by_id(user_id: str | ObjectId) -> Optional[UserInDB]:
    oid = _validate_object_id(user_id)
    doc = await users_col().find_one({"_id": oid})
    return UserInDB.model_validate(doc) if doc else None


async def create_user(
    db: AsyncIOMotorDatabase,
    email: str,
    hashed_password: str,
    name: str,
    role: str = "standard",
) -> UserInDB:
    user_doc = {
        "email": email,
        "hashed_password": hashed_password,
        "name": name,
        "role": role,
    }
    result = await db["users"].insert_one(user_doc)
    inserted = await db["users"].find_one({"_id": result.inserted_id})
    return UserInDB.model_validate(inserted)


async def update_user_name(
    user_id: str | ObjectId, new_name: str
) -> Optional[UserInDB]:
    oid = _validate_object_id(user_id)
    await users_col().update_one({"_id": oid}, {"$set": {"name": new_name}})
    doc = await users_col().find_one({"_id": oid})
    return UserInDB.model_validate(doc) if doc else None


async def update_user_password(
    user_id: str | ObjectId, new_hashed_password: str
) -> Optional[UserInDB]:
    oid = _validate_object_id(user_id)
    await users_col().update_one(
        {"_id": oid}, {"$set": {"hashed_password": new_hashed_password}}
    )
    doc = await users_col().find_one({"_id": oid})
    return UserInDB.model_validate(doc) if doc else None


async def set_user_role(user_id: str | ObjectId, role: str) -> Optional[UserInDB]:
    oid = _validate_object_id(user_id)
    await users_col().update_one({"_id": oid}, {"$set": {"role": role}})
    doc = await users_col().find_one({"_id": oid})
    return UserInDB.model_validate(doc) if doc else None


async def delete_user(user_id: str | ObjectId) -> bool:
    oid = _validate_object_id(user_id)
    res = await users_col().delete_one({"_id": oid})
    return res.deleted_count == 1


def to_public_user(user: UserInDB) -> UserPublic:
    return UserPublic.model_validate(
        user.model_dump(by_alias=True, exclude={"hashed_password"})
    )
