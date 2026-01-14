"""
Visualization utility functions for EDA and model evaluation.
"""
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.config import DIRECTORIES
from src.utils.logger import setup_logger

logger = setup_logger("visualizations")

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_target_distribution(y: pd.Series, save_path: Optional[Path] = None) -> None:
    """
    Plot target variable distribution for regression.
    
    Args:
        y: Target variable series
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    axes[0].hist(y, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Temperature (°C)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Target Variable Distribution (pm temperature)')
    axes[0].axvline(y.mean(), color='red', linestyle='--', label=f'Mean: {y.mean():.2f}°C')
    axes[0].legend()
    
    # Box plot
    axes[1].boxplot(y, vert=True)
    axes[1].set_ylabel('Temperature (°C)')
    axes[1].set_title('Target Variable Box Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Target distribution plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_feature_distributions(df: pd.DataFrame, columns: List[str], save_path: Optional[Path] = None) -> None:
    """
    Plot distributions of selected features.
    
    Args:
        df: DataFrame with features
        columns: List of column names to plot
        save_path: Path to save the plot
    """
    n_cols = len(columns)
    n_rows = (n_cols + 2) // 3
    
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, col in enumerate(columns[:len(axes)]):
        if col in df.columns:
            df[col].hist(bins=50, ax=axes[i], edgecolor='black', alpha=0.7)
            axes[i].set_title(f'{col} Distribution')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
            axes[i].axvline(df[col].mean(), color='red', linestyle='--', alpha=0.7)
    
    # Hide extra subplots
    for i in range(len(columns), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Feature distribution plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_correlation_matrix(df: pd.DataFrame, save_path: Optional[Path] = None) -> None:
    """
    Plot correlation matrix heatmap.
    
    Args:
        df: DataFrame with numerical features
        save_path: Path to save the plot
    """
    plt.figure(figsize=(12, 10))
    correlation = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Correlation matrix plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_target_vs_features(df: pd.DataFrame, target: str, features: List[str], 
                           save_path: Optional[Path] = None) -> None:
    """
    Plot target variable vs feature relationships.
    
    Args:
        df: DataFrame with features and target
        target: Target column name
        features: List of feature names to plot
        save_path: Path to save the plot
    """
    n_features = len(features)
    n_cols = min(3, n_features)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes
    else:
        axes = axes.flatten()
    
    for i, feature in enumerate(features[:len(axes)]):
        if feature in df.columns:
            axes[i].scatter(df[feature], df[target], alpha=0.5, s=10)
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel(target)
            axes[i].set_title(f'{target} vs {feature}')
            axes[i].grid(True, alpha=0.3)
    
    # Hide extra subplots
    for i in range(len(features), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Target vs features plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_actual_vs_predicted(y_actual: np.ndarray, y_pred: np.ndarray, 
                            save_path: Optional[Path] = None) -> None:
    """
    Plot actual vs predicted values for regression.
    
    Args:
        y_actual: Actual target values
        y_pred: Predicted target values
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Scatter plot
    axes[0].scatter(y_actual, y_pred, alpha=0.5, s=20)
    min_val = min(y_actual.min(), y_pred.min())
    max_val = max(y_actual.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Temperature (°C)')
    axes[0].set_ylabel('Predicted Temperature (°C)')
    axes[0].set_title('Actual vs Predicted')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Residual plot
    residuals = y_actual - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, s=20)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Temperature (°C)')
    axes[1].set_ylabel('Residuals (°C)')
    axes[1].set_title('Residual Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Actual vs predicted plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_residual_distribution(residuals: np.ndarray, save_path: Optional[Path] = None) -> None:
    """
    Plot residual distribution.
    
    Args:
        residuals: Residual values (actual - predicted)
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    axes[0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(residuals.mean(), color='red', linestyle='--', 
                   label=f'Mean: {residuals.mean():.2f}°C')
    axes[0].set_xlabel('Residuals (°C)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Residual Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot for normality check
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (Normality Check)')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Residual distribution plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_feature_importance(feature_names: List[str], importances: np.ndarray, 
                            top_n: int = 20, save_path: Optional[Path] = None) -> None:
    """
    Plot feature importance.
    
    Args:
        feature_names: List of feature names
        importances: Feature importance values
        top_n: Number of top features to display
        save_path: Path to save the plot
    """
    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Feature importance plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_error_distribution(y_actual: np.ndarray, y_pred: np.ndarray, 
                           save_path: Optional[Path] = None) -> None:
    """
    Plot error distribution.
    
    Args:
        y_actual: Actual target values
        y_pred: Predicted target values
        save_path: Path to save the plot
    """
    errors = y_actual - y_pred
    
    plt.figure(figsize=(10, 6))
    plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(errors.mean(), color='red', linestyle='--', 
               label=f'Mean Error: {errors.mean():.2f}°C')
    plt.axvline(errors.median(), color='green', linestyle='--', 
               label=f'Median Error: {errors.median():.2f}°C')
    plt.xlabel('Error (Actual - Predicted) (°C)')
    plt.ylabel('Frequency')
    plt.title('Error Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Error distribution plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


if __name__ == "__main__":
    # Test visualizations
    import pandas as pd
    import numpy as np
    
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    data = {
        'feature1': np.random.randn(n_samples),
        'feature2': np.random.randn(n_samples),
        'target': np.random.randn(n_samples) * 10 + 50
    }
    df = pd.DataFrame(data)
    
    # Test plots
    plot_target_distribution(df['target'])
    plot_feature_distributions(df, ['feature1', 'feature2'])



