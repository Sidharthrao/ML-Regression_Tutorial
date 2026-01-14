# Electric Motor Temperature Prediction ML Pipeline

An industry-ready machine learning regression pipeline for predicting permanent magnet tooth temperature (pm) in electric motors based on operational parameters.

## Project Overview

This project implements a complete ML pipeline for motor temperature prediction using:
- **Dataset**: Electric motor operational data from SQLite database
- **Task**: Regression (predicting pm temperature in °C)
- **Features**: Voltage components (u_q, u_d), current components (i_q, i_d), coolant temperature, motor speed, ambient temperature
- **Deployment**: Both batch script and Flask API

## Project Structure

```
Electric motor temperature prediction/
├── config/              # Configuration parameters
├── src/                 # Source code
│   ├── data/           # Data loading and splitting
│   ├── preprocessing/   # Feature engineering and preprocessing
│   ├── models/         # Model training
│   ├── evaluation/     # Model evaluation
│   └── utils/          # Utility functions
├── scripts/            # Training and prediction scripts
├── api/                # Flask API endpoints
├── notebooks/          # Jupyter notebooks for EDA and pipeline
├── models/             # Saved model artifacts
├── logs/               # Application logs
├── reports/            # Evaluation reports and plots
└── tests/              # Unit tests
```

## Setup Instructions

### 1. Virtual Environment Setup

The project uses a shared virtual environment at the repository root:

```bash
# Navigate to repository root
cd /path/to/Project-Rogue

# Create virtual environment (if not exists)
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate      # On Windows
```

### 2. Install Dependencies

```bash
# Navigate to project directory
cd "Inttrvu/Capstone_Projects/Capstone_Project - Regression/Electric motor temperature prediction"

# Install requirements
pip install -r requirements.txt
```

### 3. Database Setup

The database file is located at:
```
Inttrvu/Capstone_Projects/Database.db
```

The project automatically uses this database. Ensure the `Electric_motors` table exists with the required columns:
- profile_id, u_q, u_d, i_q, i_d, coolant, motor_speed, ambient, pm

## Usage

### Training the Model

Train the model using the provided script:

```bash
# Activate virtual environment first
source ../../../../venv/bin/activate

# Run training script
python scripts/train_model.py
```

The training pipeline will:
1. Load data from the database
2. Split into train (70%), validation (15%), and test sets (15%)
3. Engineer domain-specific features (electrical, thermal, motor operation)
4. Preprocess data (handle missing values, outliers, scaling)
5. Train multiple models (XGBoost, LightGBM, Random Forest, Ridge) with hyperparameter tuning
6. Evaluate on validation and test sets
7. Save model artifacts to `models/` directory
8. Generate evaluation report in `reports/model_report.md`

### Batch Prediction

Make predictions on new data from a CSV file:

```bash
python scripts/predict.py --input data/new_measurements.csv --output predictions.csv
```

The script will:
- Load saved model and preprocessor
- Apply consistent preprocessing
- Generate predictions with temperature values
- Save results to CSV file

### Flask API

Start the Flask API for real-time predictions:

```bash
python api/app.py
```

The API will start on `http://0.0.0.0:5000` by default.

#### API Endpoints

**Health Check**
```bash
GET /health
```

**Model Information**
```bash
GET /model_info
```

**Single Prediction**
```bash
POST /predict
Content-Type: application/json

{
    "profile_id": 1,
    "u_q": 10.5,
    "u_d": 5.2,
    "i_q": 3.1,
    "i_d": 1.5,
    "coolant": 45.0,
    "motor_speed": 3000,
    "ambient": 25.0
}
```

**Batch Prediction**
```bash
POST /predict_batch
Content-Type: application/json

[
    {
        "profile_id": 1,
        "u_q": 10.5,
        "u_d": 5.2,
        "i_q": 3.1,
        "i_d": 1.5,
        "coolant": 45.0,
        "motor_speed": 3000,
        "ambient": 25.0
    },
    {
        "profile_id": 2,
        ...
    }
]
```

#### Example API Usage

```python
import requests

# Single prediction
response = requests.post('http://localhost:5000/predict', json={
    "profile_id": 1,
    "u_q": 10.5,
    "u_d": 5.2,
    "i_q": 3.1,
    "i_d": 1.5,
    "coolant": 45.0,
    "motor_speed": 3000,
    "ambient": 25.0
})

result = response.json()
print(f"Predicted Temperature: {result['predicted_temperature']:.2f}°C")
```

## Model Details

### Selected Models
- **Primary Models**: XGBoost Regressor, LightGBM Regressor, Random Forest Regressor
- **Baseline Models**: Linear Regression, Ridge Regression

### Features

The model uses engineered features from raw motor data:

**Electrical Features**:
- Power calculations (u_q*i_q, u_d*i_d, total power)
- Voltage/Current ratios
- Voltage and current magnitudes
- Power factor indicators

**Thermal Features**:
- Temperature differences (coolant-ambient, pm-coolant, etc.)
- Temperature ratios
- Thermal gradients

**Motor Operation Features**:
- Motor speed interactions
- Load indicators (current magnitude)
- Efficiency proxies (power/current, power/speed)
- Torque proxies

**Interaction Features**:
- Voltage × Current interactions
- Temperature × Speed interactions
- Multi-factor combinations

### Evaluation Metrics

- **RMSE**: Root Mean Squared Error (°C)
- **MAE**: Mean Absolute Error (°C)
- **R²**: Coefficient of Determination
- **MAPE**: Mean Absolute Percentage Error (%)
- **Residual Analysis**: Normality, homoscedasticity checks

## Model Artifacts

After training, the following files are saved in `models/`:
- `preprocessor.pkl`: Preprocessing pipeline
- `model.pkl`: Trained model
- `feature_names.pkl`: Feature names for consistency

## Reports

Evaluation reports and visualizations are saved in `reports/`:
- `model_report.md`: Comprehensive evaluation report
- `actual_vs_predicted_*.png`: Actual vs predicted scatter plots
- `residual_distribution_*.png`: Residual distribution plots
- `error_distribution_*.png`: Error distribution plots
- `feature_importance_*.png`: Feature importance plots
- `shap_summary.png`: SHAP summary plot (if available)

## Configuration

Model and pipeline settings can be modified in `config/config.py`:
- Data split ratios
- Model hyperparameters
- Feature engineering options
- Preprocessing strategies
- Evaluation thresholds

## Notebooks

### Electric_Motor_Temperature_Pipeline.ipynb

The main pipeline notebook that combines all modular code in execution sequence with detailed explanations. This notebook demonstrates:
- Complete end-to-end ML pipeline
- Justification for each component
- Domain-specific insights
- How modular code fits together

### EDA_Motor_Temperature.ipynb

Comprehensive exploratory data analysis notebook with:
- Data exploration
- Target variable analysis
- Feature correlations
- Domain-specific insights
- Outlier detection

## Logging

Application logs are saved to `logs/motor_temperature_prediction.log`. Log levels can be configured in the logger setup.

## Troubleshooting

### Database Connection Issues
- Verify database path in `config/config.py`
- Ensure database file exists and is accessible
- Check table name matches `DB_TABLE_NAME` in config

### Model Not Found
- Ensure training script has been run successfully
- Check that model files exist in `models/` directory

### Memory Issues
- Reduce `chunk_size` in data loader for systems with limited RAM
- Consider using smaller sample sizes for evaluation

### SHAP Plot Generation Fails
- SHAP is optional and requires sufficient memory
- Reduce `sample_size` in `generate_shap_plots()` if needed

## Performance Considerations

- **Training**: Expect 30-60 minutes for full dataset with hyperparameter tuning
- **Prediction**: ~1000 predictions/second on modern hardware
- **Memory**: Requires ~8GB RAM for full dataset processing

## Future Enhancements

- Real-time streaming predictions
- Model versioning and A/B testing
- Online learning for model updates
- Enhanced feature engineering with time series patterns
- Ensemble methods with multiple models
- Uncertainty quantification (prediction intervals)

## License

See LICENSE file in repository root.

## Contact

For questions or issues, please contact the project maintainer.



