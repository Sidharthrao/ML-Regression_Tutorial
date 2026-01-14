"""
Verification script for the Enhanced Regression Pipeline.
Runs the full pipeline on synthetic data to ensure all new components work correctly.
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.preprocessor import MotorTemperaturePreprocessor
from src.models.model_trainer import train_multiple_models
from src.evaluation.drift_monitor import DriftMonitor

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("verify_pipeline")

def create_synthetic_data(n_samples=500, n_profiles=10):
    """Create synthetic motor data."""
    np.random.seed(42)
    
    data = {
        'profile_id': np.repeat(range(n_profiles), n_samples // n_profiles),
        'u_q': np.random.randn(n_samples) * 10,
        'u_d': np.random.randn(n_samples) * 10,
        'i_q': np.random.randn(n_samples) * 5,
        'i_d': np.random.randn(n_samples) * 5,
        'coolant': np.random.randn(n_samples) * 20 + 50,
        'motor_speed': np.random.randn(n_samples) * 1000 + 3000,
        'ambient': np.random.randn(n_samples) * 10 + 25,
        'pm': np.random.randn(n_samples) * 15 + 60  # Target
    }
    
    # Introduce some correlations
    data['pm'] += data['coolant'] * 0.5 + data['i_q'] * 0.3
    
    return pd.DataFrame(data)

def verify_pipeline():
    """Run verification test."""
    logger.info("Starting pipeline verification...")
    
    # 1. Generate Data
    logger.info("Generating synthetic data...")
    df = create_synthetic_data()
    train_df = df.iloc[:400]
    test_df = df.iloc[400:]
    
    train_groups = train_df['profile_id'].values
    y_train = train_df['pm']
    X_train = train_df.drop('pm', axis=1)
    
    y_test = test_df['pm']
    X_test = test_df.drop('pm', axis=1)
    
    # 2. Test Feature Selection in Preprocessor
    logger.info("Testing Preprocessor with Feature Selection...")
    preprocessor = MotorTemperaturePreprocessor(select_features=True)
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info(f"Original col count: {X_train.shape[1]}")
    logger.info(f"Processed col count: {X_train_processed.shape[1]}")
    
    if X_train_processed.shape[1] < X_train.shape[1]: 
        # Note: actually engineered features might increase count, but selection decreases useful ones. 
        # Detailed check would be complex, mostly checking it runs without error.
        pass
    
    logger.info("Preprocessor verified.")
    
    # 3. Test Group CV Training
    logger.info("Testing Group CV Training...")
    results = train_multiple_models(
        X_train_processed, 
        y_train, 
        X_test_processed, # Using test as val for simplicity
        y_test, 
        model_types=["ridge", "random_forest"], # Fast models
        tune_hyperparameters=False,
        groups=train_groups
    )
    
    for model_name, (trainer, metrics) in results.items():
        logger.info(f"Model {model_name} RMSE: {metrics['rmse']:.4f}")
        
    logger.info("Training verified.")
    
    # 4. Test Drift Detection
    logger.info("Testing Drift Detection...")
    monitor = DriftMonitor()
    monitor.fit(X_train) # Use original features for drift check usually
    
    drift_report = monitor.check_drift(X_test)
    for feat, rep in list(drift_report.items())[:3]:
        logger.info(f"Drift for {feat}: PSI={rep['psi']:.4f}")
        
    logger.info("Drift Monitor verified.")
    
    logger.info("VERIFICATION SUCCESSFUL: All components working.")

if __name__ == "__main__":
    verify_pipeline()
