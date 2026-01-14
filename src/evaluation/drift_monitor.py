"""
Drift Detection Module.

This module implements methods to detect data drift between reference (training)
and current (inference) datasets. It uses statistical tests and stability indices.
"""
import pandas as pd
import numpy as np
from typing import Dict, Union, List, Tuple
from scipy import stats
import logging

# Configure logger
logger = logging.getLogger("drift_monitor")

class DriftMonitor:
    """
    Monitor for detecting data drift in features and target variables.
    
    Supports:
    - Population Stability Index (PSI)
    - Kolmogorov-Smirnov (KS) Test for continuous variables
    """
    
    def __init__(self, threshold_psi: float = 0.2, threshold_pvalue: float = 0.05):
        """
        Initialize Drift Monitor.
        
        Args:
            threshold_psi: PSI threshold for drift alert (default 0.2)
            threshold_pvalue: P-value threshold for statistical tests
        """
        self.threshold_psi = threshold_psi
        self.threshold_pvalue = threshold_pvalue
        self.reference_data_ = None
        
    def fit(self, X: pd.DataFrame) -> 'DriftMonitor':
        """
        Set reference data for drift comparison.
        
        Args:
            X: Reference DataFrame (usually training data)
            
        Returns:
            self
        """
        self.reference_data_ = X.copy()
        logger.info(f"DriftMonitor fitted with {len(X)} reference samples.")
        return self
        
    def check_drift(self, current_data: pd.DataFrame) -> Dict[str, Dict]:
        """
        Check for drift in the current dataset compared to reference.
        
        Args:
            current_data: New data to check
            
        Returns:
            Dictionary with drift report for each feature
        """
        if self.reference_data_ is None:
            raise ValueError("DriftMonitor must be fitted with reference data first.")
            
        drift_report = {}
        
        # Check common columns
        common_cols = [c for c in self.reference_data_.columns if c in current_data.columns]
        
        for col in common_cols:
            if np.issubdtype(self.reference_data_[col].dtype, np.number):
                psi = self._calculate_psi(self.reference_data_[col], current_data[col])
                ks_stat, p_value = stats.ks_2samp(self.reference_data_[col], current_data[col])
                
                is_drifting = psi > self.threshold_psi or p_value < self.threshold_pvalue
                
                drift_report[col] = {
                    "psi": psi,
                    "ks_p_value": p_value,
                    "drift_detected": is_drifting,
                    "severity": "High" if psi > 0.2 else ("Medium" if psi > 0.1 else "Low")
                }
                
        return drift_report
    
    def _calculate_psi(self, expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
        """
        Calculate Population Stability Index (PSI).
        
        Args:
            expected: Reference data distribution
            actual: Current data distribution
            buckets: Number of buckets for quantization
        
        Returns:
            PSI value
        """
        def scale_range(input, min_val, max_val):
            input += (1e-6) # Validation for 0 values
            scale = (100 - 0) / (max_val - min_val)
            return input * scale

        breakpoints = np.linspace(0, 100, buckets + 1)
        
        # Create breakpoints based on percentiles of expected data
        try:
            expected_percents = np.percentile(expected, breakpoints)
        except:
             # Fallback if percentile calculation fails (e.g. too few unique values)
             expected_percents = np.linspace(expected.min(), expected.max(), buckets + 1)
             
        # Drop duplicates in breakpoints
        expected_percents = np.unique(expected_percents)
        
        # Bin data
        expected_cnts = np.histogram(expected, expected_percents)[0]
        actual_cnts = np.histogram(actual, expected_percents)[0]
        
        # Calculate fractions
        expected_dist = expected_cnts / len(expected)
        actual_dist = actual_cnts / len(actual)
        
        # Handle zero frequencies
        expected_dist = np.where(expected_dist == 0, 0.0001, expected_dist)
        actual_dist = np.where(actual_dist == 0, 0.0001, actual_dist)
        
        # Calculate PSI
        psi_vals = (expected_dist - actual_dist) * np.log(expected_dist / actual_dist)
        psi = np.sum(psi_vals)
        
        return psi

if __name__ == "__main__":
    # Test Drift Monitor
    monitor = DriftMonitor()
    
    # Generate synthetic data
    ref = pd.DataFrame({'a': np.random.normal(0, 1, 1000)})
    curr_ok = pd.DataFrame({'a': np.random.normal(0, 1, 1000)})
    curr_drift = pd.DataFrame({'a': np.random.normal(2, 1, 1000)})
    
    monitor.fit(ref)
    
    print("\n--- No Drift Check ---")
    report_ok = monitor.check_drift(curr_ok)
    print(f"PSI: {report_ok['a']['psi']:.4f}, Drift: {report_ok['a']['drift_detected']}")
    
    print("\n--- Drift Check ---")
    report_drift = monitor.check_drift(curr_drift)
    print(f"PSI: {report_drift['a']['psi']:.4f}, Drift: {report_drift['a']['drift_detected']}")
