"""
Preprocessing pipeline module.
Sklearn-compatible transformer for consistent preprocessing.
"""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from scipy import stats
import joblib
from typing import Optional, List
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing.feature_engineering import engineer_features
from src.preprocessing.feature_selection import FeatureSelector
from config.config import PREPROCESSING_CONFIG, FEATURE_CONFIG
from src.utils.logger import setup_logger

logger = setup_logger("preprocessor")


class OutlierHandler(BaseEstimator, TransformerMixin):
    """
    Custom transformer to handle outliers using IQR or Z-score method.
    """
    
    def __init__(self, method: str = "iqr", threshold: float = 3.0):
        """
        Initialize outlier handler.
        
        Args:
            method: Method to use ('iqr' or 'zscore')
            threshold: Threshold for outlier detection (for zscore)
        """
        self.method = method
        self.threshold = threshold
        self.outlier_bounds_ = {}
        self.is_fitted_ = False
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OutlierHandler':
        """Fit outlier handler on training data."""
        logger.debug(f"Fitting outlier handler with method: {self.method}")
        self.outlier_bounds_ = {}
        
        for col in X.select_dtypes(include=[np.number]).columns:
            if self.method == "iqr":
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                self.outlier_bounds_[col] = (lower_bound, upper_bound)
            elif self.method == "zscore":
                mean = X[col].mean()
                std = X[col].std()
                lower_bound = mean - self.threshold * std
                upper_bound = mean + self.threshold * std
                self.outlier_bounds_[col] = (lower_bound, upper_bound)
        
        self.is_fitted_ = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data by capping outliers."""
        if not self.is_fitted_:
            raise ValueError("OutlierHandler must be fitted before transform")
        
        X_transformed = X.copy()
        
        for col in self.outlier_bounds_.keys():
            if col in X_transformed.columns:
                lower_bound, upper_bound = self.outlier_bounds_[col]
                X_transformed[col] = X_transformed[col].clip(
                    lower=lower_bound, upper=upper_bound
                )
        
        return X_transformed


class MotorTemperaturePreprocessor(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible preprocessor for motor temperature prediction.
    Handles feature engineering, missing values, outliers, and scaling.
    """
    
    def __init__(
        self,
        feature_config: Optional[dict] = None,
        preprocessing_config: Optional[dict] = None,
        handle_missing: bool = True,
        handle_outliers: bool = True,
        scale_features: bool = True,
        select_features: bool = True
    ):
        """
        Initialize preprocessor.
        
        Args:
            feature_config: Configuration for feature engineering
            preprocessing_config: Configuration for preprocessing steps
            handle_missing: Whether to handle missing values
            handle_outliers: Whether to handle outliers
            scale_features: Whether to scale features
        """
        self.feature_config = feature_config or FEATURE_CONFIG
        self.preprocessing_config = preprocessing_config or PREPROCESSING_CONFIG
        self.handle_missing = handle_missing
        self.handle_outliers = handle_outliers
        self.scale_features = scale_features
        self.select_features = select_features
        
        # Transformers
        missing_strategy = self.preprocessing_config.get("missing_value_strategy", "median")
        self.imputer = SimpleImputer(strategy=missing_strategy)
        
        outlier_method = self.preprocessing_config.get("outlier_method", "iqr")
        self.outlier_handler = OutlierHandler(method=outlier_method)
        
        scaler_type = self.preprocessing_config.get("scaler_type", "standard")
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "robust":
            self.scaler = RobustScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()
            
        # Feature Selector
        selection_method = self.preprocessing_config.get("feature_selection_method", "importance")
        self.feature_selector = FeatureSelector(method=selection_method)
        
        # Feature names after transformation
        self.feature_names_ = None
        self.is_fitted_ = False
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'MotorTemperaturePreprocessor':
        """
        Fit the preprocessor on training data.
        
        Args:
            X: Feature DataFrame
            y: Target Series (optional, not used)
        
        Returns:
            Self
        """
        logger.info("Fitting preprocessor")
        
        # Step 1: Feature engineering
        X_features = engineer_features(X.copy())
        
        # Step 2: Handle missing values
        if self.handle_missing:
            logger.debug("Fitting imputer")
            X_imputed = self.imputer.fit_transform(X_features.select_dtypes(include=[np.number]))
            X_features_num = pd.DataFrame(
                X_imputed,
                columns=X_features.select_dtypes(include=[np.number]).columns,
                index=X_features.index
            )
            # Keep non-numeric columns
            X_features_non_num = X_features.select_dtypes(exclude=[np.number])
            X_features = pd.concat([X_features_num, X_features_non_num], axis=1)
        else:
            X_features_num = X_features.select_dtypes(include=[np.number])
        
        # Step 3: Handle outliers
        if self.handle_outliers:
            logger.debug("Fitting outlier handler")
            self.outlier_handler.fit(X_features_num)
            X_features_num = self.outlier_handler.transform(X_features_num)
        
        # Step 4: Scaling
        if self.scale_features:
            logger.debug("Fitting scaler")
            self.scaler.fit(X_features_num)
            
        # Step 5: Feature Selection
        if self.select_features:
            logger.debug("Fitting feature selector")
            # We use the scaled features for selection
            self.feature_selector.fit(X_features_num, y)
            X_features_num = self.feature_selector.transform(X_features_num)
        
        # Store feature names
        self.feature_names_ = list(X_features_num.columns)
        self.is_fitted_ = True
        
        logger.info(f"Preprocessor fitted. Features: {len(self.feature_names_)}")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.
        
        Args:
            X: Feature DataFrame
        
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted_:
            raise ValueError("Preprocessor must be fitted before transform")
        
        logger.debug("Transforming data")
        
        # Step 1: Feature engineering
        X_features = engineer_features(X.copy())
        
        # Step 2: Handle missing values
        if self.handle_missing:
            X_imputed = self.imputer.transform(X_features.select_dtypes(include=[np.number]))
            X_features_num = pd.DataFrame(
                X_imputed,
                columns=X_features.select_dtypes(include=[np.number]).columns,
                index=X_features.index
            )
            X_features_non_num = X_features.select_dtypes(exclude=[np.number])
            X_features = pd.concat([X_features_num, X_features_non_num], axis=1)
        else:
            X_features_num = X_features.select_dtypes(include=[np.number])
        
        # Step 3: Handle outliers
        if self.handle_outliers:
            X_features_num = self.outlier_handler.transform(X_features_num)
        
        # Step 4: Scaling
        if self.scale_features:
            X_scaled = self.scaler.transform(X_features_num)
            X_features_num = pd.DataFrame(
                X_scaled,
                columns=X_features_num.columns,
                index=X_features_num.index
            )
            
        # Step 5: Feature Selection
        if self.select_features:
            X_features_num = self.feature_selector.transform(X_features_num)
        
        # Ensure same feature order as training
        X_features_num = X_features_num[[col for col in self.feature_names_ if col in X_features_num.columns]]
        
        logger.debug(f"Transformed data shape: {X_features_num.shape}")
        return X_features_num
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)
    
    def save(self, filepath: Path) -> None:
        """Save preprocessor to disk."""
        logger.info(f"Saving preprocessor to {filepath}")
        joblib.dump(self, filepath)
    
    @staticmethod
    def load(filepath: Path) -> 'MotorTemperaturePreprocessor':
        """Load preprocessor from disk."""
        logger.info(f"Loading preprocessor from {filepath}")
        return joblib.load(filepath)


if __name__ == "__main__":
    # Test preprocessor
    import pandas as pd
    
    # Create sample data
    sample_data = {
        "profile_id": range(100),
        "u_q": np.random.randn(100) * 10,
        "u_d": np.random.randn(100) * 10,
        "i_q": np.random.randn(100) * 5,
        "i_d": np.random.randn(100) * 5,
        "coolant": np.random.randn(100) * 20 + 50,
        "motor_speed": np.random.randn(100) * 1000 + 3000,
        "ambient": np.random.randn(100) * 10 + 25,
    }
    
    df = pd.DataFrame(sample_data)
    preprocessor = MotorTemperaturePreprocessor()
    X_transformed = preprocessor.fit_transform(df)
    print(f"Original shape: {df.shape}")
    print(f"Transformed shape: {X_transformed.shape}")
    print(f"Feature names: {preprocessor.feature_names_[:10]}...")



