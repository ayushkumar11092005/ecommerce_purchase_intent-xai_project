# System Architecture - E-Commerce Purchase Intent Prediction

## Overview
This project implements a modular MLOps pipeline for predicting e-commerce customer purchase intent using machine learning and Explainable AI (XAI).

## Architecture Components
1. **Data Ingestion & Validation (`src/data/`)**: Loads raw session data (`ecommerce_sessions.csv`) and validates schema.
2. **Preprocessing (`src/preprocessing/`)**: Handles encoding, scaling, and data cleaning via pipeline transformers.
3. **Feature Engineering (`src/features/`)**: Builds behavioral features and handles feature selection.
4. **Modeling (`src/models/`)**: Trains and evaluates classification algorithms (e.g., Random Forest).
5. **Explainability (`src/explain/`)**: Generates model explanations using SHAP and LIME.
6. **API & Dashboard (`src/api/` & `dashboard/`)**: Serves predictions via FastAPI and provides an interactive Streamlit UI.