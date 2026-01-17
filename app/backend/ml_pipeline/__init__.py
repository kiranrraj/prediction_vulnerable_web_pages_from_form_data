# app/backend/ml_pipeline/__init__.py

"""
ML / dataset pipeline package.

This will eventually contain:

- dataset_manager.py  → reading / normalizing / merging datasets
- training.py         → model training
- inference.py        → loading model + running predictions

The backend API (admin_pipeline.py) can import functions from here
to run jobs from the UI.
"""
