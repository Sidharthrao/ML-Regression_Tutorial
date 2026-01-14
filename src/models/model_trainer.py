"""
Model training module.
Handles model training with hyperparameter tuning for regression.
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Tuple
import joblib
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_score, KFold, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from config.config import (
    MODEL_CONFIG, XGBOOST_PARAMS, LIGHTGBM_PARAMS, RANDOM_FOREST_PARAMS,
    RIDGE_PARAMS, MODEL_PATHS, DIRECTORIES
)
from src.utils.logger import setup_logger

logger = setup_logger("model_trainer")

# Try importing Optuna for hyperparameter tuning
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    logger.warning("Optuna not available. Using default hyperparameters.")


class MotorTemperatureModelTrainer:
    """Model trainer for motor temperature prediction (regression)."""
    
    def __init__(
        self,
        model_type: str = "xgboost",
        random_state: int = 42
    ):
        """
        Initialize model trainer.
        
        Args:
            model_type: Type of model ('xgboost', 'lightgbm', 'random_forest', 'linear', 'ridge')
            random_state: Random seed
        """
        self.model_type = model_type.lower()
        self.random_state = random_state
        
        self.model = None
        self.best_params_ = None
        
        logger.info(f"Initialized trainer with model_type={model_type}")
    
    def _create_model(self, params: Optional[Dict] = None) -> Any:
        """Create model instance based on model_type."""
        if params is None:
            params = {}
        
        if self.model_type == "xgboost":
            default_params = XGBOOST_PARAMS.copy()
            default_params.update(params)
            default_params['random_state'] = self.random_state
            return XGBRegressor(**default_params)
        
        elif self.model_type == "lightgbm":
            default_params = LIGHTGBM_PARAMS.copy()
            default_params.update(params)
            default_params['random_state'] = self.random_state
            return LGBMRegressor(**default_params)
        
        elif self.model_type == "random_forest":
            rf_params = RANDOM_FOREST_PARAMS.copy()
            rf_params.update(params)
            rf_params['random_state'] = self.random_state
            rf_params['n_jobs'] = -1
            return RandomForestRegressor(**rf_params)
        
        elif self.model_type == "linear":
            lr_params = {
                'n_jobs': -1,
                **params
            }
            return LinearRegression(**lr_params)
        
        elif self.model_type == "ridge":
            ridge_params = RIDGE_PARAMS.copy()
            ridge_params.update(params)
            ridge_params['random_state'] = self.random_state
            return Ridge(**ridge_params)
        
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
    
    def _optuna_objective(self, trial, X: pd.DataFrame, y: pd.Series, groups: Optional[np.ndarray] = None) -> float:
        """Objective function for Optuna hyperparameter tuning."""
        if self.model_type == "xgboost":
            params = {
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
            }
        elif self.model_type == "lightgbm":
            params = {
                'num_leaves': trial.suggest_int('num_leaves', 15, 127),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            }
        elif self.model_type == "random_forest":
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 5, 30),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            }
        elif self.model_type == "ridge":
            params = {
                'alpha': trial.suggest_float('alpha', 0.1, 10.0, log=True),
            }
        else:
            params = {}
        
        # Create model with suggested parameters
        model = self._create_model(params)
        
        # Cross-validation
        if groups is not None:
            cv = GroupKFold(n_splits=5)
        else:
            cv = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
            
        scores = cross_val_score(
            model, X, y, groups=groups, cv=cv, 
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        
        return scores.mean()
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        tune_hyperparameters: bool = False,
        n_trials: int = 50,
        groups: Optional[np.ndarray] = None
    ) -> 'MotorTemperatureModelTrainer':
        """
        Train the model.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            tune_hyperparameters: Whether to tune hyperparameters
            n_trials: Number of trials for hyperparameter tuning
        
        Returns:
            Self
        """
        logger.info(f"Training {self.model_type} model")
        logger.info(f"Training data shape: {X.shape}")
        logger.info(f"Target statistics - Mean: {y.mean():.2f}, Std: {y.std():.2f}")
        
        # Hyperparameter tuning
        if tune_hyperparameters and OPTUNA_AVAILABLE:
            logger.info(f"Starting hyperparameter tuning with {n_trials} trials")
            study = optuna.create_study(direction='maximize')
            study.optimize(
                lambda trial: self._optuna_objective(trial, X, y, groups),
                n_trials=n_trials,
                show_progress_bar=True
            )
            self.best_params_ = study.best_params
            logger.info(f"Best hyperparameters: {self.best_params_}")
            logger.info(f"Best CV score: {study.best_value:.4f}")
            
            # Create model with best parameters
            self.model = self._create_model(self.best_params_)
        else:
            if tune_hyperparameters and not OPTUNA_AVAILABLE:
                logger.warning("Optuna not available, using default hyperparameters")
            self.model = self._create_model()
        
        # Train model
        logger.info("Training model...")
        self.model.fit(X, y)
        logger.info("Model training completed")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature DataFrame
        
        Returns:
            Predicted values
        """
        if self.model is None:
            raise ValueError("Model must be fitted before prediction")
        
        return self.model.predict(X)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Feature DataFrame
            y: Actual target values
        
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model must be fitted before evaluation")
        
        y_pred = self.predict(X)
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'r2': r2_score(y, y_pred),
            'mape': np.mean(np.abs((y - y_pred) / (y + 1e-8))) * 100  # Mean Absolute Percentage Error
        }
        
        logger.info(f"Model Performance:")
        logger.info(f"  RMSE: {metrics['rmse']:.4f}°C")
        logger.info(f"  MAE: {metrics['mae']:.4f}°C")
        logger.info(f"  R²: {metrics['r2']:.4f}")
        logger.info(f"  MAPE: {metrics['mape']:.2f}%")
        
        return metrics
    
    def get_feature_importance(self, feature_names: Optional[list] = None) -> Dict[str, float]:
        """
        Get feature importance.
        
        Args:
            feature_names: List of feature names
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if self.model is None:
            raise ValueError("Model must be fitted before getting feature importance")
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            if feature_names is None:
                feature_names = [f'feature_{i}' for i in range(len(importances))]
            return dict(zip(feature_names, importances))
        elif hasattr(self.model, 'coef_'):
            # For linear models
            coef = self.model.coef_
            if feature_names is None:
                feature_names = [f'feature_{i}' for i in range(len(coef))]
            return dict(zip(feature_names, np.abs(coef)))
        else:
            logger.warning("Model does not support feature importance")
            return {}
    
    def save(self, filepath: Optional[Path] = None) -> None:
        """Save model to disk."""
        if self.model is None:
            raise ValueError("Model must be fitted before saving")
        
        if filepath is None:
            filepath = MODEL_PATHS["model"]
        
        logger.info(f"Saving model to {filepath}")
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, filepath)
        logger.info("Model saved successfully")
    
    @staticmethod
    def load(filepath: Path, model_type: str = "xgboost") -> 'MotorTemperatureModelTrainer':
        """Load model from disk."""
        logger.info(f"Loading model from {filepath}")
        model = joblib.load(filepath)
        
        trainer = MotorTemperatureModelTrainer(model_type=model_type)
        trainer.model = model
        return trainer


def train_multiple_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_types: Optional[list] = None,
    tune_hyperparameters: bool = False,
    groups: Optional[np.ndarray] = None
) -> Dict[str, Tuple[MotorTemperatureModelTrainer, Dict[str, float]]]:
    """
    Train multiple models and compare their performance.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        model_types: List of model types to train
        tune_hyperparameters: Whether to tune hyperparameters
    
    Returns:
        Dictionary mapping model names to (trainer, metrics) tuples
    """
    if model_types is None:
        model_types = ["xgboost", "lightgbm", "random_forest", "ridge"]
    
    results = {}
    
    for model_type in model_types:
        logger.info(f"\n{'='*50}")
        logger.info(f"Training {model_type} model")
        logger.info(f"{'='*50}")
        
        trainer = MotorTemperatureModelTrainer(model_type=model_type)
        trainer.fit(X_train, y_train, tune_hyperparameters=tune_hyperparameters, groups=groups)
        
        metrics = trainer.evaluate(X_val, y_val)
        results[model_type] = (trainer, metrics)
    
    # Find best model
    best_model = min(results.items(), key=lambda x: x[1][1]['rmse'])
    logger.info(f"\n{'='*50}")
    logger.info(f"Best model: {best_model[0]} (RMSE: {best_model[1][1]['rmse']:.4f}°C)")
    logger.info(f"{'='*50}\n")
    
    return results


if __name__ == "__main__":
    # Test model trainer
    import pandas as pd
    import numpy as np
    
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    X = pd.DataFrame({
        'feature1': np.random.randn(n_samples),
        'feature2': np.random.randn(n_samples),
        'feature3': np.random.randn(n_samples),
    })
    y = pd.Series(X['feature1'] * 2 + X['feature2'] * 1.5 + np.random.randn(n_samples) * 0.5)
    
    trainer = MotorTemperatureModelTrainer(model_type="xgboost")
    trainer.fit(X, y, tune_hyperparameters=False)
    metrics = trainer.evaluate(X, y)
    print(f"Metrics: {metrics}")



