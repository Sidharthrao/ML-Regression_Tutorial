"""
Feature Selection Module.

This module implements automated feature selection techniques to improve model
generalization and reduce complexity. It supports Recursive Feature Elimination (RFE)
and SelectFromModel strategies.
"""
import pandas as pd
import numpy as np
from typing import List, Union, Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso
import logging

# Configure logger
logger = logging.getLogger("feature_selection")

class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Custom transformer for feature selection using various strategies.
    
    Supported methods:
    - 'rfe': Recursive Feature Elimination
    - 'importance': Select based on feature importance (SelectFromModel)
    - 'correlation': Remove highly correlated features
    """
    
    def __init__(
        self,
        method: str = "importance",
        n_features_to_select: Optional[int] = None,
        correlation_threshold: float = 0.95,
        estimator: Optional[BaseEstimator] = None,
        random_state: int = 42
    ):
        """
        Initialize Feature Selector.
        
        Args:
            method: Selection method ('rfe', 'importance', 'correlation')
            n_features_to_select: Number of features to keep (None for auto)
            correlation_threshold: Threshold for removing correlated features
            estimator: Estimator to use for selection (default: RandomForest)
            random_state: Random seed
        """
        self.method = method
        self.n_features_to_select = n_features_to_select
        self.correlation_threshold = correlation_threshold
        self.random_state = random_state
        
        # Default estimator if none provided
        if estimator is None:
            self.estimator = RandomForestRegressor(
                n_jobs=-1,
                random_state=self.random_state,
                n_estimators=100
            )
        else:
            self.estimator = estimator
            
        self.selected_features_: List[str] = []
        self.is_fitted_ = False
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureSelector':
        """
        Fit the feature selector to the data.
        
        Args:
            X: Training features
            y: Training target
            
        Returns:
            self
        """
        logger.info(f"Fitting FeatureSelector with method='{self.method}'")
        
        # Ensure input is DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        if self.method == "correlation":
            self.selected_features_ = self._select_by_correlation(X)
            
        elif self.method == "rfe":
            self.selected_features_ = self._select_by_rfe(X, y)
            
        elif self.method == "importance":
            self.selected_features_ = self._select_by_importance(X, y)
            
        else:
            logger.warning(f"Unknown method '{self.method}'. Keeping all features.")
            self.selected_features_ = list(X.columns)
            
        self.is_fitted_ = True
        logger.info(f"Selected {len(self.selected_features_)} out of {len(X.columns)} features.")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Reduce X to selected features.
        
        Args:
            X: Input DataFrame
            
        Returns:
            DataFrame with only selected features
        """
        if not self.is_fitted_:
            raise ValueError("FeatureSelector must be fitted before transform")
            
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        # Return only selected features
        # Handle case where columns might be missing if X is different from fit X
        available_features = [f for f in self.selected_features_ if f in X.columns]
        
        if len(available_features) < len(self.selected_features_):
            logger.warning("Some selected features are missing in input data.")
            
        return X[available_features]
        
    def _select_by_correlation(self, X: pd.DataFrame) -> List[str]:
        """Remove highly correlated features."""
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        to_drop = [column for column in upper.columns if any(upper[column] > self.correlation_threshold)]
        
        selected = [col for col in X.columns if col not in to_drop]
        logger.info(f"Dropped {len(to_drop)} correlated features (> {self.correlation_threshold})")
        return selected

    def _select_by_rfe(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """Select features using Recursive Feature Elimination."""
        rfe = RFE(
            estimator=self.estimator,
            n_features_to_select=self.n_features_to_select
        )
        rfe.fit(X, y)
        selected = list(X.columns[rfe.support_])
        return selected
        
    def _select_by_importance(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """Select features using model importance."""
        self.estimator.fit(X, y)
        selector = SelectFromModel(
            self.estimator,
            max_features=self.n_features_to_select,
            prefit=True
        )
        # Get support mask
        mask = selector.get_support()
        selected = list(X.columns[mask])
        return selected
