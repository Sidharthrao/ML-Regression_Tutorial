"""
Model evaluation module.
Handles model evaluation with regression metrics and visualizations.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, List
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from config.config import DIRECTORIES, EVALUATION_CONFIG
from src.utils.logger import setup_logger
from src.utils.visualizations import (
    plot_actual_vs_predicted, plot_residual_distribution,
    plot_feature_importance, plot_error_distribution
)

logger = setup_logger("model_evaluator")


def calculate_regression_metrics(
    y_actual: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics.
    
    Args:
        y_actual: Actual target values
        y_pred: Predicted target values
    
    Returns:
        Dictionary of evaluation metrics
    """
    metrics = {
        'rmse': np.sqrt(mean_squared_error(y_actual, y_pred)),
        'mae': mean_absolute_error(y_actual, y_pred),
        'r2': r2_score(y_actual, y_pred),
        'mape': mean_absolute_percentage_error(y_actual, y_pred) * 100,
    }
    
    # Additional metrics
    metrics['mse'] = mean_squared_error(y_actual, y_pred)
    metrics['max_error'] = np.max(np.abs(y_actual - y_pred))
    metrics['median_absolute_error'] = np.median(np.abs(y_actual - y_pred))
    
    # Explained variance
    metrics['explained_variance'] = 1 - np.var(y_actual - y_pred) / np.var(y_actual)
    
    return metrics


def analyze_residuals(y_actual: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Analyze residual patterns.
    
    Args:
        y_actual: Actual target values
        y_pred: Predicted target values
    
    Returns:
        Dictionary of residual statistics
    """
    residuals = y_actual - y_pred
    
    residual_stats = {
        'mean_residual': np.mean(residuals),
        'std_residual': np.std(residuals),
        'min_residual': np.min(residuals),
        'max_residual': np.max(residuals),
        'median_residual': np.median(residuals),
    }
    
    # Check for patterns (normality, homoscedasticity)
    from scipy import stats
    _, p_value = stats.normaltest(residuals)
    residual_stats['normality_p_value'] = p_value
    residual_stats['is_normal'] = p_value > 0.05
    
    return residual_stats


class ModelEvaluator:
    """Model evaluator for regression tasks."""
    
    def __init__(
        self,
        model=None,
        feature_names: Optional[List[str]] = None,
        save_plots: bool = True
    ):
        """
        Initialize model evaluator.
        
        Args:
            model: Trained model (optional, can be set later)
            feature_names: List of feature names
            save_plots: Whether to save evaluation plots
        """
        self.model = model
        self.feature_names = feature_names
        self.save_plots = save_plots
        self.reports_dir = DIRECTORIES["reports"]
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Model evaluator initialized")
    
    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_name: str = "test"
    ) -> Dict[str, any]:
        """
        Comprehensive model evaluation.
        
        Args:
            X: Feature DataFrame
            y: Actual target values
            dataset_name: Name of dataset (for saving plots)
        
        Returns:
            Dictionary containing metrics and evaluation results
        """
        if self.model is None:
            raise ValueError("Model must be provided")
        
        logger.info(f"Evaluating model on {dataset_name} set")
        
        # Make predictions
        y_pred = self.model.predict(X)
        
        # Calculate metrics
        metrics = calculate_regression_metrics(y, y_pred)
        residual_stats = analyze_residuals(y, y_pred)
        
        # Log results
        logger.info(f"Evaluation Metrics ({dataset_name}):")
        logger.info(f"  RMSE: {metrics['rmse']:.4f}°C")
        logger.info(f"  MAE: {metrics['mae']:.4f}°C")
        logger.info(f"  R²: {metrics['r2']:.4f}")
        logger.info(f"  MAPE: {metrics['mape']:.2f}%")
        logger.info(f"  Explained Variance: {metrics['explained_variance']:.4f}")
        
        logger.info(f"Residual Statistics:")
        logger.info(f"  Mean: {residual_stats['mean_residual']:.4f}°C")
        logger.info(f"  Std: {residual_stats['std_residual']:.4f}°C")
        logger.info(f"  Is Normal: {residual_stats['is_normal']}")
        
        # Create visualizations
        if self.save_plots:
            self._create_visualizations(y, y_pred, dataset_name)
        
        # Get feature importance if available
        feature_importance = None
        if hasattr(self.model, 'feature_importances_') and self.feature_names:
            feature_importance = dict(zip(
                self.feature_names,
                self.model.feature_importances_
            ))
        elif hasattr(self.model, 'coef_') and self.feature_names:
            feature_importance = dict(zip(
                self.feature_names,
                np.abs(self.model.coef_)
            ))
        
        return {
            'metrics': metrics,
            'residual_stats': residual_stats,
            'predictions': y_pred,
            'feature_importance': feature_importance
        }
    
    def _create_visualizations(
        self,
        y_actual: np.ndarray,
        y_pred: np.ndarray,
        dataset_name: str
    ) -> None:
        """Create and save evaluation visualizations."""
        logger.info(f"Creating visualizations for {dataset_name} set")
        
        # Actual vs Predicted
        plot_actual_vs_predicted(
            y_actual, y_pred,
            save_path=self.reports_dir / f"actual_vs_predicted_{dataset_name}.png"
        )
        
        # Residual distribution
        residuals = y_actual - y_pred
        plot_residual_distribution(
            residuals,
            save_path=self.reports_dir / f"residual_distribution_{dataset_name}.png"
        )
        
        # Error distribution
        plot_error_distribution(
            y_actual, y_pred,
            save_path=self.reports_dir / f"error_distribution_{dataset_name}.png"
        )
        
        # Feature importance
        if self.model and self.feature_names:
            try:
                if hasattr(self.model, 'feature_importances_'):
                    importances = self.model.feature_importances_
                elif hasattr(self.model, 'coef_'):
                    importances = np.abs(self.model.coef_)
                else:
                    importances = None
                
                if importances is not None:
                    plot_feature_importance(
                        self.feature_names,
                        importances,
                        top_n=20,
                        save_path=self.reports_dir / f"feature_importance_{dataset_name}.png"
                    )
            except Exception as e:
                logger.warning(f"Could not create feature importance plot: {str(e)}")
    
    def generate_shap_plots(
        self,
        X: pd.DataFrame,
        max_samples: int = 100
    ) -> None:
        """
        Generate SHAP plots for model interpretation.
        
        Args:
            X: Feature DataFrame
            max_samples: Maximum number of samples to use for SHAP
        """
        if not EVALUATION_CONFIG.get("use_shap", True):
            logger.info("SHAP plots disabled in configuration")
            return
        
        try:
            import shap
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("SHAP not available. Install with: pip install shap")
            return
        
        if self.model is None:
            raise ValueError("Model must be provided")
        
        logger.info("Generating SHAP plots")
        
        # Sample data if too large
        if len(X) > max_samples:
            X_sample = X.sample(n=max_samples, random_state=42)
            logger.info(f"Sampling {max_samples} rows for SHAP analysis")
        else:
            X_sample = X
        
        try:
            # Create SHAP explainer
            if hasattr(self.model, 'predict'):
                explainer = shap.TreeExplainer(self.model) if hasattr(self.model, 'tree_') else shap.Explainer(self.model)
                shap_values = explainer(X_sample)
                
                # Summary plot
                plt = shap.plots.beeswarm(shap_values, show=False)
                plt.savefig(
                    self.reports_dir / "shap_summary.png",
                    dpi=300, bbox_inches='tight'
                )
                plt.close()
                
                logger.info("SHAP plots saved successfully")
            else:
                logger.warning("Model does not support SHAP explanation")
        except Exception as e:
            logger.error(f"Error generating SHAP plots: {str(e)}")
    
    def generate_report(
        self,
        train_results: Optional[Dict] = None,
        val_results: Optional[Dict] = None,
        test_results: Optional[Dict] = None
    ) -> str:
        """
        Generate comprehensive evaluation report in markdown format.
        
        Args:
            train_results: Training set evaluation results
            val_results: Validation set evaluation results
            test_results: Test set evaluation results
        
        Returns:
            Markdown report as string
        """
        report_lines = [
            "# Model Evaluation Report",
            "",
            "## Model Performance Summary",
            ""
        ]
        
        # Add results for each dataset
        for dataset_name, results in [
            ("Training", train_results),
            ("Validation", val_results),
            ("Test", test_results)
        ]:
            if results:
                report_lines.extend([
                    f"### {dataset_name} Set",
                    "",
                    "#### Metrics",
                    f"- **RMSE**: {results['metrics']['rmse']:.4f}°C",
                    f"- **MAE**: {results['metrics']['mae']:.4f}°C",
                    f"- **R²**: {results['metrics']['r2']:.4f}",
                    f"- **MAPE**: {results['metrics']['mape']:.2f}%",
                    f"- **Explained Variance**: {results['metrics']['explained_variance']:.4f}",
                    "",
                    "#### Residual Analysis",
                    f"- **Mean Residual**: {results['residual_stats']['mean_residual']:.4f}°C",
                    f"- **Std Residual**: {results['residual_stats']['std_residual']:.4f}°C",
                    f"- **Residual Normality**: {results['residual_stats']['is_normal']}",
                    "",
                ])
        
        # Feature importance
        if test_results and test_results.get('feature_importance'):
            report_lines.extend([
                "## Feature Importance",
                "",
                "Top 10 Most Important Features:",
                ""
            ])
            
            importance_dict = test_results['feature_importance']
            sorted_features = sorted(
                importance_dict.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
            
            for i, (feature, importance) in enumerate(sorted_features, 1):
                report_lines.append(f"{i}. **{feature}**: {importance:.4f}")
            
            report_lines.append("")
        
        report_lines.extend([
            "## Visualizations",
            "",
            "The following visualizations have been saved:",
            "- Actual vs Predicted scatter plots",
            "- Residual distribution plots",
            "- Error distribution plots",
            "- Feature importance plots",
            ""
        ])
        
        report = "\n".join(report_lines)
        
        # Save report
        report_path = self.reports_dir / "model_report.md"
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Evaluation report saved to {report_path}")
        return report


if __name__ == "__main__":
    # Test evaluator
    import pandas as pd
    import numpy as np
    from sklearn.linear_model import LinearRegression
    
    # Create sample data
    np.random.seed(42)
    n_samples = 100
    X = pd.DataFrame({
        'feature1': np.random.randn(n_samples),
        'feature2': np.random.randn(n_samples),
    })
    y = pd.Series(X['feature1'] * 2 + np.random.randn(n_samples) * 0.5)
    
    # Train simple model
    model = LinearRegression()
    model.fit(X, y)
    
    # Evaluate
    evaluator = ModelEvaluator(model=model, feature_names=list(X.columns))
    results = evaluator.evaluate(X, y, dataset_name="test")
    print(f"Metrics: {results['metrics']}")

