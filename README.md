# Breast Cancer Diagnosis Prediction System

A comprehensive machine learning system for predicting breast cancer diagnosis (Benign vs Malignant) based on cell nuclei characteristics extracted from fine needle aspirate (FNA) images.

## Overview

This project implements multiple machine learning algorithms to classify breast tumors as benign or malignant using the Wisconsin Breast Cancer Diagnostic dataset. The system achieves over 97% accuracy through ensemble model comparison and hyperparameter optimization.

## Features

- **Multiple ML Algorithms**: Logistic Regression, K-Nearest Neighbors, Random Forest, Linear Discriminant Analysis, Quadratic Discriminant Analysis, SVM, and Gradient Boosting
- **Automated Model Selection**: Automatically selects and tunes the best performing model
- **Feature Engineering**: Correlation-based feature selection to reduce multicollinearity
- **Interactive Web Interface**: Streamlit-based application for real-time predictions
- **Batch Processing**: Support for CSV file uploads for multiple predictions
- **Comprehensive Visualizations**: ROC curves, confusion matrices, feature importance plots

## Project Structure

```
cancer_diagnosis_ml_system/
├── data/
│   └── data.csv                 # Wisconsin Breast Cancer dataset
├── models/                      # Saved trained models
│   ├── cancer_diagnosis_model.pkl
│   └── data_processor.pkl
├── visualizations/              # Generated plots and charts
├── data_preprocessing.py        # Data loading and preprocessing utilities
├── model_training.py            # ML model implementations
├── train.py                     # Training pipeline script
├── app.py                       # Streamlit web application
├── visualization.py             # Plotting and visualization functions
├── pyproject.toml               # uv project configuration
├── uv.lock                      # Locked dependencies
├── requirements.txt             # Python dependencies (pip)
└── README.md                    # This file
```

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for fast, reliable Python package management.

### Option 1: Using uv (Recommended)

1. Clone this repository or download the project files

2. Install dependencies with uv:
```bash
uv sync
```

3. All commands can be run with `uv run`:
```bash
uv run train.py
uv run streamlit run app.py
```

### Option 2: Traditional pip

1. Clone this repository or download the project files

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Models

Run the training pipeline to train and compare all models:

**With uv:**
```bash
uv run train.py
```

**With pip:**
```bash
python train.py
```

This will:
- Load and preprocess the dataset
- Train 7 different classifiers
- Perform cross-validation
- Select the best performing model
- Tune hyperparameters
- Save the trained model and preprocessor
- Display comprehensive performance metrics

### Running the Web Application

Launch the Streamlit web interface:

**With uv:**
```bash
uv run streamlit run app.py
```

**With pip:**
```bash
streamlit run app.py
```

The application provides two prediction modes:

1. **Manual Input**: Enter individual patient measurements using sliders
2. **Batch Upload**: Upload a CSV file with multiple patient records

### Making Predictions Programmatically

```python
import pickle
import pandas as pd

# Load trained model and preprocessor
with open('models/cancer_diagnosis_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/data_processor.pkl', 'rb') as f:
    processor = pickle.load(f)

# Prepare input data
input_data = pd.DataFrame([{
    'radius_mean': 14.5,
    'texture_mean': 19.2,
    'perimeter_mean': 92.0,
    # ... other features
}])

# Scale and predict
input_scaled = processor.scaler.transform(input_data[processor.feature_names])
prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0]

print(f"Diagnosis: {'Malignant' if prediction == 1 else 'Benign'}")
print(f"Confidence: {probability[prediction] * 100:.2f}%")
```

## Dataset

The Wisconsin Breast Cancer Diagnostic dataset contains features computed from digitized images of fine needle aspirate (FNA) of breast masses. Each sample includes:

- **30 Features**: 10 measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) computed for mean, standard error, and worst values
- **569 Samples**: 357 benign, 212 malignant
- **Binary Classification**: Benign (B) or Malignant (M)

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Linear Discriminant Analysis | 97.37% | 96.55% | 96.55% | 96.55% | 99.12% |
| Logistic Regression | 97.20% | 95.83% | 97.18% | 96.50% | 99.08% |
| Random Forest | 96.50% | 95.24% | 95.77% | 95.50% | 98.95% |
| SVM | 96.50% | 94.64% | 96.92% | 95.77% | 98.87% |
| Gradient Boosting | 96.15% | 94.44% | 96.30% | 95.36% | 98.76% |

## Key Techniques

### Data Preprocessing
- Removal of highly correlated features (threshold > 0.85)
- StandardScaler normalization
- Stratified train-test split (75/25)

### Model Training
- Cross-validation (5-fold)
- Grid search hyperparameter tuning
- Multiple evaluation metrics (accuracy, precision, recall, F1, ROC-AUC)

### Feature Selection
- Correlation analysis to remove redundant features
- Dimensionality reduction while maintaining model performance

## Visualizations

The system generates several visualization plots:

- **Correlation Heatmap**: Shows relationships between features
- **Model Comparison**: Bar chart comparing all model accuracies
- **ROC Curves**: Receiver Operating Characteristic curves for all models
- **Confusion Matrix**: Prediction performance breakdown
- **Feature Importance**: Identifies most influential features (for tree-based models)

## Technical Requirements

- Python 3.10+
- uv (recommended) or pip
- scikit-learn 1.3+
- pandas 2.0+
- numpy 1.24+
- streamlit 1.28+
- matplotlib 3.7+
- seaborn 0.12+

## Important Note

This system is designed for educational and research purposes. It should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare professionals for medical advice and diagnosis.

## Model Limitations

- Performance is based on the Wisconsin dataset and may vary with new data
- Features must match the training data format exactly
- Model assumes input measurements are from FNA imaging technique
- Does not account for temporal changes or patient history

## Future Enhancements

- Deep learning models (CNN, ensemble neural networks)
- SHAP/LIME explainability for individual predictions
- Real-time image processing from FNA scans
- Integration with medical imaging systems
- Multi-class cancer subtype classification
- Time-series analysis for prognosis prediction

## License

This project is provided as-is for educational purposes.

## Dataset Citation

The Wisconsin Breast Cancer dataset is publicly available and widely used in machine learning research.
