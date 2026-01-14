"""
Main training script for Electric Motor Temperature Prediction.
Orchestrates the complete ML pipeline from data loading to model evaluation.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import (
    DATABASE_PATH, DB_TABLE_NAME, TARGET_COLUMN, MODEL_CONFIG,
    MODEL_PATHS, DIRECTORIES, ensure_directories
)
from src.data.data_loader import load_and_prepare_data
from src.data.data_splitter import split_data, split_features_target
from src.preprocessing.preprocessor import MotorTemperaturePreprocessor
from src.models.model_trainer import MotorTemperatureModelTrainer, train_multiple_models
from src.evaluation.model_evaluator import ModelEvaluator
from src.utils.logger import setup_logger

logger = setup_logger("train_model")


def main():
    """Main training pipeline."""
    logger.info("="*60)
    logger.info("Electric Motor Temperature Prediction - Training Pipeline")
    logger.info("="*60)
    
    # Ensure directories exist
    ensure_directories()
    
    # Step 1: Load data
    logger.info("\n[Step 1] Loading data from database...")
    df = load_and_prepare_data(
        db_path=DATABASE_PATH,
        table_name=DB_TABLE_NAME,
        chunk_size=100000,
        max_rows=None  # Load all data
    )
    logger.info(f"Loaded {len(df):,} rows with {len(df.columns)} columns")
    
    # Step 2: Split data
    logger.info("\n[Step 2] Splitting data into train/validation/test sets...")
    train_df, val_df, test_df = split_data(
        df,
        time_based=False,  # Use random splitting (set to True if profile_id is sequential)
        random_state=MODEL_CONFIG["random_state"]
    )
    
    # Extract groups for Cross-Validation (profile_id)
    train_groups = train_df['profile_id'].values if 'profile_id' in train_df.columns else None
    
    logger.info(f"Extracted training groups: {len(train_groups) if train_groups is not None else 'None'}")
    
    # Step 3: Separate features and target
    logger.info("\n[Step 3] Separating features and target...")
    X_train, y_train = split_features_target(train_df, TARGET_COLUMN)
    X_val, y_val = split_features_target(val_df, TARGET_COLUMN)
    X_test, y_test = split_features_target(test_df, TARGET_COLUMN)
    
    logger.info(f"Training features: {X_train.shape}")
    logger.info(f"Validation features: {X_val.shape}")
    logger.info(f"Test features: {X_test.shape}")
    
    # Step 4: Preprocessing
    logger.info("\n[Step 4] Fitting preprocessor...")
    preprocessor = MotorTemperaturePreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info(f"Processed training features: {X_train_processed.shape}")
    logger.info(f"Feature names: {len(preprocessor.feature_names_)} features")
    
    # Save preprocessor
    logger.info("\n[Step 5] Saving preprocessor...")
    preprocessor.save(MODEL_PATHS["preprocessor"])
    
    # Save feature names
    import joblib
    joblib.dump(preprocessor.feature_names_, MODEL_PATHS["feature_names"])
    logger.info(f"Preprocessor and feature names saved")
    
    # Step 6: Train multiple models and select best
    logger.info("\n[Step 6] Training multiple models...")
    model_types = ["xgboost", "lightgbm", "random_forest", "ridge"]
    
    results = train_multiple_models(
        X_train_processed,
        y_train,
        X_val_processed,
        y_val,
        model_types=model_types,
        tune_hyperparameters=True,  # Enable hyperparameter tuning
        groups=train_groups
    )
    
    # Select best model based on validation RMSE
    best_model_name = min(results.items(), key=lambda x: x[1][1]['rmse'])[0]
    best_trainer, best_val_metrics = results[best_model_name]
    
    logger.info(f"\n[Step 7] Best model selected: {best_model_name}")
    logger.info(f"Validation RMSE: {best_val_metrics['rmse']:.4f}°C")
    
    # Step 8: Final evaluation on test set
    logger.info("\n[Step 8] Evaluating best model on test set...")
    test_metrics = best_trainer.evaluate(X_test_processed, y_test)
    
    # Step 9: Create comprehensive evaluation
    logger.info("\n[Step 9] Generating evaluation reports and visualizations...")
    evaluator = ModelEvaluator(
        model=best_trainer.model,
        feature_names=preprocessor.feature_names_,
        save_plots=True
    )
    
    # Evaluate on all sets
    train_results = evaluator.evaluate(X_train_processed, y_train, dataset_name="train")
    val_results = evaluator.evaluate(X_val_processed, y_val, dataset_name="val")
    test_results = evaluator.evaluate(X_test_processed, y_test, dataset_name="test")
    
    # Generate SHAP plots if enabled
    try:
        evaluator.generate_shap_plots(X_test_processed, max_samples=100)
    except Exception as e:
        logger.warning(f"Could not generate SHAP plots: {str(e)}")
    
    # Generate report
    report = evaluator.generate_report(
        train_results=train_results,
        val_results=val_results,
        test_results=test_results
    )
    
    # Step 10: Save best model
    logger.info("\n[Step 10] Saving best model...")
    best_trainer.save(MODEL_PATHS["model"])
    logger.info(f"Model saved to {MODEL_PATHS['model']}")
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("Training Pipeline Completed Successfully!")
    logger.info("="*60)
    logger.info(f"Best Model: {best_model_name}")
    logger.info(f"Test Set Performance:")
    logger.info(f"  RMSE: {test_metrics['rmse']:.4f}°C")
    logger.info(f"  MAE: {test_metrics['mae']:.4f}°C")
    logger.info(f"  R²: {test_metrics['r2']:.4f}")
    logger.info(f"  MAPE: {test_metrics['mape']:.2f}%")
    logger.info(f"\nModel artifacts saved to: {DIRECTORIES['models']}")
    logger.info(f"Evaluation reports saved to: {DIRECTORIES['reports']}")
    logger.info("="*60)


if __name__ == "__main__":
    main()



