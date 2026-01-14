"""
Data splitting module.
Handles train/validation/test splitting for regression tasks.
"""
import pandas as pd
import numpy as np
from typing import Tuple, Optional
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.config import TRAIN_SIZE, VAL_SIZE, TEST_SIZE, TARGET_COLUMN
from src.utils.logger import setup_logger

logger = setup_logger("data_splitter")


def split_data(
    df: pd.DataFrame,
    train_size: float = None,
    val_size: float = None,
    test_size: float = None,
    random_state: int = 42,
    time_based: bool = False,
    time_column: str = "profile_id"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets.
    
    For regression, we can use simple random splitting or time-based splitting
    if profile_id indicates sequential measurements.
    
    Args:
        df: Input DataFrame
        train_size: Proportion of data for training (defaults to config)
        val_size: Proportion of data for validation (defaults to config)
        test_size: Proportion of data for testing (defaults to config)
        random_state: Random seed for reproducibility
        time_based: Whether to use time-based splitting (preserves temporal order)
        time_column: Column name for time-based splitting
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    if train_size is None:
        train_size = TRAIN_SIZE
    if val_size is None:
        val_size = VAL_SIZE
    if test_size is None:
        test_size = TEST_SIZE
    
    # Validate split sizes
    total_size = train_size + val_size + test_size
    if not np.isclose(total_size, 1.0):
        raise ValueError(f"Split sizes must sum to 1.0, got {total_size}")
    
    logger.info(f"Splitting data: train={train_size:.1%}, val={val_size:.1%}, test={test_size:.1%}")
    
    if time_based and time_column in df.columns:
        # Time-based splitting: sort by time column and split sequentially
        logger.info("Using time-based splitting")
        df_sorted = df.sort_values(by=time_column).reset_index(drop=True)
        
        n_total = len(df_sorted)
        n_train = int(n_total * train_size)
        n_val = int(n_total * val_size)
        
        train_df = df_sorted.iloc[:n_train].copy()
        val_df = df_sorted.iloc[n_train:n_train + n_val].copy()
        test_df = df_sorted.iloc[n_train + n_val:].copy()
    else:
        # Random splitting: use sklearn's train_test_split approach
        logger.info("Using random splitting")
        np.random.seed(random_state)
        
        # Shuffle data
        df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        n_total = len(df_shuffled)
        n_train = int(n_total * train_size)
        n_val = int(n_total * val_size)
        
        train_df = df_shuffled.iloc[:n_train].copy()
        val_df = df_shuffled.iloc[n_train:n_train + n_val].copy()
        test_df = df_shuffled.iloc[n_train + n_val:].copy()
    
    logger.info(f"Train set: {len(train_df):,} rows ({len(train_df)/n_total:.1%})")
    logger.info(f"Validation set: {len(val_df):,} rows ({len(val_df)/n_total:.1%})")
    logger.info(f"Test set: {len(test_df):,} rows ({len(test_df)/n_total:.1%})")
    
    # Log target variable statistics for each split
    if TARGET_COLUMN in train_df.columns:
        logger.info(f"Target variable statistics:")
        logger.info(f"  Train - Mean: {train_df[TARGET_COLUMN].mean():.2f}, Std: {train_df[TARGET_COLUMN].std():.2f}")
        logger.info(f"  Val - Mean: {val_df[TARGET_COLUMN].mean():.2f}, Std: {val_df[TARGET_COLUMN].std():.2f}")
        logger.info(f"  Test - Mean: {test_df[TARGET_COLUMN].mean():.2f}, Std: {test_df[TARGET_COLUMN].std():.2f}")
    
    return train_df, val_df, test_df


def split_features_target(
    df: pd.DataFrame,
    target_column: str = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features and target.
    
    Args:
        df: Input DataFrame
        target_column: Name of target column (defaults to config TARGET_COLUMN)
    
    Returns:
        Tuple of (X, y) where X is features and y is target
    """
    if target_column is None:
        target_column = TARGET_COLUMN
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    logger.info(f"Split into {len(X.columns)} features and target '{target_column}'")
    return X, y


if __name__ == "__main__":
    # Test data splitting
    from src.data.data_loader import load_and_prepare_data
    
    df = load_and_prepare_data(max_rows=10000)
    train_df, val_df, test_df = split_data(df)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")



