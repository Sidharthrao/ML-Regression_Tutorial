"""
Feature engineering module.
Creates domain-specific features from electric motor operational data.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.config import FEATURE_CONFIG
from src.utils.logger import setup_logger

logger = setup_logger("feature_engineering")


def create_electrical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create electrical features from voltage and current components.
    
    These features capture power, magnitudes, and electrical relationships
    that are fundamental to motor operation and heat generation.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with electrical features added
    """
    logger.debug("Creating electrical features")
    df_features = df.copy()
    
    # Power calculations (instantaneous power components)
    if all(col in df_features.columns for col in ["u_q", "i_q"]):
        df_features['power_q'] = df_features['u_q'] * df_features['i_q']
    
    if all(col in df_features.columns for col in ["u_d", "i_d"]):
        df_features['power_d'] = df_features['u_d'] * df_features['i_d']
    
    # Total power (sum of q and d components)
    if all(col in df_features.columns for col in ["power_q", "power_d"]):
        df_features['total_power'] = df_features['power_q'] + df_features['power_d']
    
    # Voltage magnitude (vector magnitude)
    if all(col in df_features.columns for col in ["u_q", "u_d"]):
        df_features['voltage_magnitude'] = np.sqrt(
            df_features['u_q'] ** 2 + df_features['u_d'] ** 2
        )
    
    # Current magnitude (vector magnitude)
    if all(col in df_features.columns for col in ["i_q", "i_d"]):
        df_features['current_magnitude'] = np.sqrt(
            df_features['i_q'] ** 2 + df_features['i_d'] ** 2
        )
    
    # Voltage/Current ratios (impedance indicators)
    if all(col in df_features.columns for col in ["u_q", "i_q"]):
        df_features['u_q_i_q_ratio'] = np.where(
            df_features['i_q'] != 0,
            df_features['u_q'] / df_features['i_q'],
            0
        )
    
    if all(col in df_features.columns for col in ["u_d", "i_d"]):
        df_features['u_d_i_d_ratio'] = np.where(
            df_features['i_d'] != 0,
            df_features['u_d'] / df_features['i_d'],
            0
        )
    
    # Apparent power (voltage magnitude * current magnitude)
    if all(col in df_features.columns for col in ["voltage_magnitude", "current_magnitude"]):
        df_features['apparent_power'] = (
            df_features['voltage_magnitude'] * df_features['current_magnitude']
        )
    
    # Power factor indicator (ratio of real to apparent power)
    if all(col in df_features.columns for col in ["total_power", "apparent_power"]):
        df_features['power_factor'] = np.where(
            df_features['apparent_power'] != 0,
            df_features['total_power'] / df_features['apparent_power'],
            0
        )
    
    return df_features


def create_thermal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create thermal features from temperature measurements.
    
    These features capture thermal gradients, ratios, and heat transfer
    relationships that directly relate to motor temperature.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with thermal features added
    """
    logger.debug("Creating thermal features")
    df_features = df.copy()
    
    # Temperature differences (thermal gradients)
    if all(col in df_features.columns for col in ["coolant", "ambient"]):
        df_features['coolant_ambient_diff'] = df_features['coolant'] - df_features['ambient']
        df_features['ambient_coolant_diff'] = df_features['ambient'] - df_features['coolant']
    
    if all(col in df_features.columns for col in ["pm", "coolant"]):
        df_features['pm_coolant_diff'] = df_features['pm'] - df_features['coolant']
    
    if all(col in df_features.columns for col in ["pm", "ambient"]):
        df_features['pm_ambient_diff'] = df_features['pm'] - df_features['ambient']
    
    # Temperature ratios
    if all(col in df_features.columns for col in ["coolant", "ambient"]):
        df_features['coolant_ambient_ratio'] = np.where(
            df_features['ambient'] != 0,
            df_features['coolant'] / df_features['ambient'],
            1.0
        )
    
    if all(col in df_features.columns for col in ["pm", "ambient"]):
        df_features['pm_ambient_ratio'] = np.where(
            df_features['ambient'] != 0,
            df_features['pm'] / df_features['ambient'],
            1.0
        )
    
    if all(col in df_features.columns for col in ["pm", "coolant"]):
        df_features['pm_coolant_ratio'] = np.where(
            df_features['coolant'] != 0,
            df_features['pm'] / df_features['coolant'],
            1.0
        )
    
    # Thermal efficiency indicators
    if all(col in df_features.columns for col in ["coolant", "ambient"]):
        # Heat transfer coefficient proxy
        df_features['thermal_gradient'] = abs(df_features['coolant_ambient_diff'])
    
    return df_features


def create_motor_operation_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create motor operation features from speed and electrical parameters.
    
    These features capture operating conditions, load indicators, and
    efficiency proxies that affect motor temperature.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with motor operation features added
    """
    logger.debug("Creating motor operation features")
    df_features = df.copy()
    
    # Motor speed interactions
    if "motor_speed" in df_features.columns:
        # Speed squared (for non-linear relationships)
        df_features['motor_speed_squared'] = df_features['motor_speed'] ** 2
        
        # Speed normalized (if needed for scaling)
        if df_features['motor_speed'].max() > 0:
            df_features['motor_speed_normalized'] = (
                df_features['motor_speed'] / df_features['motor_speed'].max()
            )
    
    # Load indicators (current magnitude is a proxy for load)
    if "current_magnitude" in df_features.columns:
        df_features['load_indicator'] = df_features['current_magnitude']
    
    # Efficiency proxies
    if all(col in df_features.columns for col in ["total_power", "current_magnitude"]):
        df_features['power_per_current'] = np.where(
            df_features['current_magnitude'] != 0,
            df_features['total_power'] / df_features['current_magnitude'],
            0
        )
    
    if all(col in df_features.columns for col in ["total_power", "motor_speed"]):
        df_features['power_per_speed'] = np.where(
            df_features['motor_speed'] != 0,
            df_features['total_power'] / df_features['motor_speed'],
            0
        )
    
    # Torque proxy (power / speed)
    if all(col in df_features.columns for col in ["total_power", "motor_speed"]):
        df_features['torque_proxy'] = np.where(
            df_features['motor_speed'] != 0,
            df_features['total_power'] / df_features['motor_speed'],
            0
        )
    
    return df_features


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features between different variables.
    
    These features capture non-linear relationships and interactions
    that may not be captured by individual features.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with interaction features added
    """
    logger.debug("Creating interaction features")
    df_features = df.copy()
    
    # Voltage × Current interactions
    if all(col in df_features.columns for col in ["u_q", "i_q"]):
        df_features['u_q_i_q_interaction'] = df_features['u_q'] * df_features['i_q']
    
    if all(col in df_features.columns for col in ["u_d", "i_d"]):
        df_features['u_d_i_d_interaction'] = df_features['u_d'] * df_features['i_d']
    
    # Temperature × Speed interactions
    if all(col in df_features.columns for col in ["coolant", "motor_speed"]):
        df_features['coolant_speed_interaction'] = (
            df_features['coolant'] * df_features['motor_speed']
        )
    
    if all(col in df_features.columns for col in ["ambient", "motor_speed"]):
        df_features['ambient_speed_interaction'] = (
            df_features['ambient'] * df_features['motor_speed']
        )
    
    # Power × Temperature interactions
    if all(col in df_features.columns for col in ["total_power", "coolant"]):
        df_features['power_coolant_interaction'] = (
            df_features['total_power'] * df_features['coolant']
        )
    
    # Current × Temperature interactions
    if all(col in df_features.columns for col in ["current_magnitude", "coolant"]):
        df_features['current_coolant_interaction'] = (
            df_features['current_magnitude'] * df_features['coolant']
        )
    
    # Multi-factor combinations
    if all(col in df_features.columns for col in ["total_power", "motor_speed", "coolant"]):
        df_features['power_speed_coolant'] = (
            df_features['total_power'] * df_features['motor_speed'] * df_features['coolant']
        )
    
    return df_features


def create_profile_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create profile-based features if profile_id indicates sequential data.
    
    These features capture temporal patterns, rates of change, and
    running statistics that may be important for temperature prediction.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with profile features added
    """
    logger.debug("Creating profile-based features")
    df_features = df.copy()
    
    if "profile_id" not in df_features.columns:
        logger.warning("profile_id not found, skipping profile features")
        return df_features
    
    # Sort by profile_id to ensure temporal order
    df_features = df_features.sort_values(by="profile_id").reset_index(drop=True)
    
    # Temperature rate of change (if target is available)
    if "pm" in df_features.columns:
        df_features['pm_rate_of_change'] = df_features['pm'].diff()
        df_features['pm_rate_of_change'] = df_features['pm_rate_of_change'].fillna(0)
    
    # Running averages (window size = 5)
    window_size = 5
    if "pm" in df_features.columns:
        df_features['pm_running_mean'] = df_features['pm'].rolling(
            window=window_size, min_periods=1
        ).mean()
    
    if "total_power" in df_features.columns:
        df_features['power_running_mean'] = df_features['total_power'].rolling(
            window=window_size, min_periods=1
        ).mean()
    
    # Cumulative operating indicators
    if "profile_id" in df_features.columns:
        df_features['cumulative_profiles'] = (
            df_features.groupby(df_features.index // 100).cumcount() + 1
        )
    
    return df_features


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Complete feature engineering pipeline.
    
    Creates all domain-specific features based on configuration.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with all engineered features
    """
    logger.info("Starting feature engineering pipeline")
    df_features = df.copy()
    
    # Apply feature engineering based on configuration
    if FEATURE_CONFIG.get("use_electrical_features", True):
        df_features = create_electrical_features(df_features)
    
    if FEATURE_CONFIG.get("use_thermal_features", True):
        df_features = create_thermal_features(df_features)
    
    if FEATURE_CONFIG.get("use_motor_operation_features", True):
        df_features = create_motor_operation_features(df_features)
    
    if FEATURE_CONFIG.get("use_interaction_features", True):
        df_features = create_interaction_features(df_features)
    
    if FEATURE_CONFIG.get("use_profile_features", True):
        df_features = create_profile_features(df_features)
    
    logger.info(f"Feature engineering completed. Shape: {df_features.shape}")
    logger.info(f"Original features: {len(df.columns)}, New features: {len(df_features.columns)}")
    
    return df_features


if __name__ == "__main__":
    # Test feature engineering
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
        "pm": np.random.randn(100) * 15 + 60,
    }
    
    df = pd.DataFrame(sample_data)
    df_engineered = engineer_features(df)
    print(f"Original shape: {df.shape}")
    print(f"Engineered shape: {df_engineered.shape}")
    print(f"New columns: {set(df_engineered.columns) - set(df.columns)}")



