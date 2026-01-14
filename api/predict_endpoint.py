"""
Prediction endpoint logic for Flask API.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.config import MODEL_PATHS, TARGET_COLUMN
from src.preprocessing.preprocessor import MotorTemperaturePreprocessor
from src.models.model_trainer import MotorTemperatureModelTrainer
from src.utils.logger import setup_logger
import joblib

logger = setup_logger("predict_endpoint")

# Global variables for model artifacts (loaded once at startup)
_model = None
_preprocessor = None
_feature_names = None
_model_type = "xgboost"  # Default model type


def initialize_model(model_type: str = "xgboost"):
    """Initialize model artifacts (call once at API startup)."""
    global _model, _preprocessor, _feature_names, _model_type
    
    if _model is None:
        logger.info("Initializing model artifacts...")
        _model_type = model_type
        
        try:
            _preprocessor = MotorTemperaturePreprocessor.load(MODEL_PATHS["preprocessor"])
            _model = MotorTemperatureModelTrainer.load(MODEL_PATHS["model"], model_type=model_type)
            _feature_names = joblib.load(MODEL_PATHS["feature_names"])
            
            logger.info("Model artifacts initialized successfully")
            logger.info(f"Model type: {model_type}")
            logger.info(f"Number of features: {len(_feature_names)}")
        except Exception as e:
            logger.error(f"Failed to initialize model: {str(e)}")
            raise


def predict_single(motor_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict motor temperature for a single measurement.
    
    Args:
        motor_data: Dictionary with motor operational features
    
    Returns:
        Dictionary with prediction results
    """
    global _model, _preprocessor
    
    if _model is None:
        initialize_model()
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([motor_data])
        
        # Preprocess
        X_transformed = _preprocessor.transform(df)
        
        # Predict
        prediction = _model.predict(X_transformed)[0]
        
        return {
            "profile_id": motor_data.get('profile_id', 'unknown'),
            "predicted_temperature": float(prediction),
            "unit": "°C",
            "target": "pm (permanent magnet tooth temperature)"
        }
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise ValueError(f"Prediction failed: {str(e)}")


def predict_batch(motor_data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Predict motor temperature for multiple measurements.
    
    Args:
        motor_data_list: List of motor measurement dictionaries
    
    Returns:
        List of prediction results
    """
    global _model, _preprocessor
    
    if _model is None:
        initialize_model()
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame(motor_data_list)
        
        # Preprocess
        X_transformed = _preprocessor.transform(df)
        
        # Predict
        predictions = _model.predict(X_transformed)
        
        # Format results
        results = []
        for i, motor_data in enumerate(motor_data_list):
            results.append({
                "profile_id": motor_data.get('profile_id', i),
                "predicted_temperature": float(predictions[i]),
                "unit": "°C",
                "target": "pm (permanent magnet tooth temperature)"
            })
        
        return results
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise ValueError(f"Batch prediction failed: {str(e)}")


def validate_motor_data(motor_data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Validate motor measurement data.
    
    Args:
        motor_data: Dictionary with motor features
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    required_fields = [
        'u_q', 'u_d', 'i_q', 'i_d', 'coolant', 'motor_speed', 'ambient'
    ]
    
    for field in required_fields:
        if field not in motor_data:
            return False, f"Missing required field: {field}"
        
        if motor_data[field] is None:
            return False, f"Field {field} cannot be None"
    
    # Validate types (should be numeric)
    numeric_fields = required_fields + ['profile_id']
    for field in numeric_fields:
        if field in motor_data:
            try:
                float(motor_data[field])
            except (ValueError, TypeError):
                return False, f"Field {field} must be numeric"
    
    # Validate ranges (basic sanity checks)
    if 'coolant' in motor_data:
        if motor_data['coolant'] < -50 or motor_data['coolant'] > 200:
            return False, f"Coolant temperature out of reasonable range: {motor_data['coolant']}°C"
    
    if 'ambient' in motor_data:
        if motor_data['ambient'] < -50 or motor_data['ambient'] > 100:
            return False, f"Ambient temperature out of reasonable range: {motor_data['ambient']}°C"
    
    return True, None


def get_model_info() -> Dict[str, Any]:
    """Get model information."""
    global _model, _preprocessor, _feature_names, _model_type
    
    if _model is None:
        initialize_model()
    
    model_type = type(_model.model).__name__ if hasattr(_model, 'model') else _model_type
    n_features = len(_feature_names) if _feature_names else None
    
    info = {
        "model_type": model_type,
        "num_features": n_features,
        "model_loaded": _model is not None,
        "target_variable": TARGET_COLUMN,
        "task": "regression"
    }
    
    if hasattr(_model, 'model') and hasattr(_model.model, 'feature_importances_'):
        info["feature_importance_available"] = True
    
    return info



