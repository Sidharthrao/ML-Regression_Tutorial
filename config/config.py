"""
Configuration module for Electric Motor Temperature Prediction ML Pipeline.
Contains all configuration parameters, paths, and hyperparameters.
"""
import os
from pathlib import Path
from typing import Dict, Any

# Project root directory - absolute path to Electric motor temperature prediction
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Database path - relative to project root (goes up to Capstone_Projects level)
DATABASE_PATH = PROJECT_ROOT.parent.parent.parent / "Database.db"

# Virtual environment path at repository root
REPO_ROOT = PROJECT_ROOT.parent.parent.parent.parent.parent
VENV_PATH = REPO_ROOT / "venv"

# Data split configuration
TRAIN_SIZE = 0.7  # 70% for training
VAL_SIZE = 0.15   # 15% for validation
TEST_SIZE = 0.15  # 15% for testing

# Directory paths (relative to PROJECT_ROOT)
DIRECTORIES = {
    "models": PROJECT_ROOT / "models",
    "logs": PROJECT_ROOT / "logs",
    "reports": PROJECT_ROOT / "reports",
    "notebooks": PROJECT_ROOT / "notebooks",
    "data": PROJECT_ROOT / "data",
}

# Model file paths
MODEL_PATHS = {
    "preprocessor": DIRECTORIES["models"] / "preprocessor.pkl",
    "model": DIRECTORIES["models"] / "model.pkl",
    "feature_names": DIRECTORIES["models"] / "feature_names.pkl",
}

# Logging configuration
LOG_CONFIG = {
    "log_file": DIRECTORIES["logs"] / "motor_temperature_prediction.log",
    "log_level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
}

# Model hyperparameters
MODEL_CONFIG = {
    "primary_model": "xgboost",  # xgboost, lightgbm, random_forest, linear, ridge
    "random_state": 42,
    "test_size": 0.15,
    "val_size": 0.15,
    "cv_folds": 5,
    "scoring_metric": "neg_mean_squared_error",  # For regression
}

# XGBoost hyperparameters
XGBOOST_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 6,
    "learning_rate": 0.1,
    "n_estimators": 100,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "random_state": 42,
}

# LightGBM hyperparameters (alternative)
LIGHTGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.1,
    "n_estimators": 100,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "random_state": 42,
}

# Random Forest hyperparameters
RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": 42,
}

# Ridge Regression hyperparameters
RIDGE_PARAMS = {
    "alpha": 1.0,
    "random_state": 42,
}

# Feature engineering configuration
FEATURE_CONFIG = {
    "use_electrical_features": True,
    "use_thermal_features": True,
    "use_motor_operation_features": True,
    "use_interaction_features": True,
    "use_profile_features": True,  # If profile_id indicates sequential data
}

# Preprocessing configuration
PREPROCESSING_CONFIG = {
    "handle_missing_values": True,
    "missing_value_strategy": "median",  # median, mean, mode
    "handle_outliers": True,
    "outlier_method": "iqr",  # iqr, zscore
    "scale_features": True,
    "scaler_type": "standard",  # standard, robust, minmax
}

# Evaluation thresholds
EVALUATION_CONFIG = {
    "metrics": ["rmse", "mae", "r2", "mape"],
    "save_plots": True,
    "use_shap": True,
}

# Database table name
DB_TABLE_NAME = "Electric_motors"  # Adjust based on actual table name

# Target variable
TARGET_COLUMN = "pm"

# Column mappings for type conversion
COLUMN_TYPES = {
    "profile_id": "int64",
    "u_q": "float64",
    "u_d": "float64",
    "i_q": "float64",
    "i_d": "float64",
    "coolant": "float64",
    "motor_speed": "float64",
    "ambient": "float64",
    "pm": "float64",
}

# API configuration
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 5000,
    "debug": False,
    "threaded": True,
}

def ensure_directories() -> None:
    """Create all necessary directories if they don't exist."""
    for dir_path in DIRECTORIES.values():
        dir_path.mkdir(parents=True, exist_ok=True)


def get_config() -> Dict[str, Any]:
    """Get all configuration as a dictionary."""
    return {
        "project_root": str(PROJECT_ROOT),
        "database_path": str(DATABASE_PATH),
        "venv_path": str(VENV_PATH),
        "directories": {k: str(v) for k, v in DIRECTORIES.items()},
        "model_paths": {k: str(v) for k, v in MODEL_PATHS.items()},
        "log_config": LOG_CONFIG,
        "model_config": MODEL_CONFIG,
        "db_table_name": DB_TABLE_NAME,
        "target_column": TARGET_COLUMN,
    }


if __name__ == "__main__":
    # Ensure directories exist
    ensure_directories()
    print("Configuration loaded successfully!")
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Database Path: {DATABASE_PATH}")
    print(f"Database exists: {DATABASE_PATH.exists()}")



