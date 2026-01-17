from __future__ import annotations
from pathlib import Path

# Backend directory: .../app/backend
BACKEND_ROOT = Path(__file__).resolve().parent.parent

# Project root: .../mca_main_projects
PROJECT_ROOT = BACKEND_ROOT.parent.parent
# Datasets root: .../mca_main_projects/datasets
DATASETS_ROOT = PROJECT_ROOT / "datasets"
PROCESSED_ROOT = DATASETS_ROOT / "processed"
# trained models
SAVED_MODELS_ROOT = PROJECT_ROOT / "saved_models"
SAVED_MODELS_FRONTEND = SAVED_MODELS_ROOT / "frontend"
SAVED_MODELS_BACKEND = SAVED_MODELS_ROOT / "backend"

# Ensure directories
PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
SAVED_MODELS_FRONTEND.mkdir(parents=True, exist_ok=True)
SAVED_MODELS_BACKEND.mkdir(parents=True, exist_ok=True)
