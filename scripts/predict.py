"""
Prediction script for Electric Motor Temperature Prediction.
Loads saved model and makes predictions on new data.
"""
import argparse
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import MODEL_PATHS, TARGET_COLUMN
from src.preprocessing.preprocessor import MotorTemperaturePreprocessor
from src.models.model_trainer import MotorTemperatureModelTrainer
from src.data.data_loader import load_data_from_db
from src.utils.logger import setup_logger
import joblib

logger = setup_logger("predict")


def predict_from_csv(
    csv_path: Path,
    output_path: Optional[Path] = None,
    model_type: str = "xgboost"
) -> pd.DataFrame:
    """
    Make predictions from CSV file.
    
    Args:
        csv_path: Path to input CSV file
        output_path: Path to save predictions (optional)
        model_type: Type of model used
    
    Returns:
        DataFrame with predictions
    """
    logger.info(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Remove target column if present
    if TARGET_COLUMN in df.columns:
        df_features = df.drop(columns=[TARGET_COLUMN])
        actual_values = df[TARGET_COLUMN]
    else:
        df_features = df
        actual_values = None
    
    # Load preprocessor and model
    logger.info("Loading preprocessor and model...")
    preprocessor = MotorTemperaturePreprocessor.load(MODEL_PATHS["preprocessor"])
    model = MotorTemperatureModelTrainer.load(MODEL_PATHS["model"], model_type=model_type)
    
    # Transform features
    logger.info("Preprocessing features...")
    X_processed = preprocessor.transform(df_features)
    
    # Make predictions
    logger.info("Making predictions...")
    predictions = model.predict(X_processed)
    
    # Create results DataFrame
    results = df_features.copy()
    results['predicted_pm'] = predictions
    
    if actual_values is not None:
        results['actual_pm'] = actual_values
        results['error'] = actual_values - predictions
        results['absolute_error'] = np.abs(results['error'])
        
        # Calculate metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        rmse = np.sqrt(mean_squared_error(actual_values, predictions))
        mae = mean_absolute_error(actual_values, predictions)
        r2 = r2_score(actual_values, predictions)
        
        logger.info(f"Prediction Metrics:")
        logger.info(f"  RMSE: {rmse:.4f}°C")
        logger.info(f"  MAE: {mae:.4f}°C")
        logger.info(f"  R²: {r2:.4f}")
    
    # Save results
    if output_path:
        results.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")
    else:
        logger.info("Predictions completed (not saved)")
    
    return results


def predict_from_dataframe(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    model_type: str = "xgboost"
) -> pd.DataFrame:
    """
    Make predictions from DataFrame.
    
    Args:
        df: Input DataFrame
        output_path: Path to save predictions (optional)
        model_type: Type of model used
    
    Returns:
        DataFrame with predictions
    """
    # Remove target column if present
    if TARGET_COLUMN in df.columns:
        df_features = df.drop(columns=[TARGET_COLUMN])
        actual_values = df[TARGET_COLUMN]
    else:
        df_features = df
        actual_values = None
    
    # Load preprocessor and model
    logger.info("Loading preprocessor and model...")
    preprocessor = MotorTemperaturePreprocessor.load(MODEL_PATHS["preprocessor"])
    model = MotorTemperatureModelTrainer.load(MODEL_PATHS["model"], model_type=model_type)
    
    # Transform features
    logger.info("Preprocessing features...")
    X_processed = preprocessor.transform(df_features)
    
    # Make predictions
    logger.info("Making predictions...")
    predictions = model.predict(X_processed)
    
    # Create results DataFrame
    results = df_features.copy()
    results['predicted_pm'] = predictions
    
    if actual_values is not None:
        results['actual_pm'] = actual_values
        results['error'] = actual_values - predictions
    
    # Save results
    if output_path:
        results.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")
    
    return results


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description="Predict motor temperature")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input CSV file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save predictions (optional)"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="xgboost",
        help="Type of model (xgboost, lightgbm, random_forest, ridge)"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    # Make predictions
    results = predict_from_csv(input_path, output_path, args.model_type)
    
    print(f"\nPredictions completed!")
    print(f"Total predictions: {len(results)}")
    if output_path:
        print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()



