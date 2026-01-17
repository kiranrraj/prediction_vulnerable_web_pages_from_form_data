# app/backend/main.py
from __future__ import annotations
import os
from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from db.database import connect_to_mongo, close_mongo_connection
from api.v1 import (
    admin_pipeline,
    scan,
    auth_routes,
    status as status_module,
    admin_models,
)

# APP INIT
app = FastAPI(title="Vulnerability Scanner API")
api_router = APIRouter(prefix="/api/v1")

# CORS
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    os.getenv("FRONTEND_URL", "http://localhost:3000"),
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# STARTUP / SHUTDOWN
@app.on_event("startup")
async def startup_event():
    await connect_to_mongo()


@app.on_event("shutdown")
async def shutdown_event():
    await close_mongo_connection()


# ROUTERS
api_router.include_router(auth_routes.router)  # /api/v1/auth/*
api_router.include_router(scan.router)  # /api/v1/scan/*
api_router.include_router(admin_pipeline.router)  # /api/v1/admin/pipeline/*
api_router.include_router(admin_models.router)  # /api/v1/admin/models/*
api_router.include_router(status_module.router)  # /api/v1/status
app.include_router(api_router)


# ROOT
@app.get("/", tags=["Diagnostics"])
async def root():
    return {
        "message": "Vulnerability Scanner API is running",
        "version": "v1",
    }
