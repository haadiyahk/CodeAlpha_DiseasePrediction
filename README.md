# Disease Prediction from Medical Data

## CodeAlpha Machine Learning Internship - Task 4

A machine learning system to predict the possibility of diseases based on patient medical data using multiple classification algorithms.

## Objective

Predict disease risk (Heart Disease, Diabetes, Breast Cancer) from patient medical records using classification techniques on structured healthcare datasets.

## Datasets

| Disease | Source | Features | Samples |
|---------|--------|----------|---------|
| Heart Disease | UCI Cleveland | 13 | ~300 |
| Diabetes | Pima Indians | 8 | 768 |
| Breast Cancer | Wisconsin (sklearn) | 30 | 569 |

### Features Used

**Heart Disease:**
- Age, Sex, Chest Pain Type, Blood Pressure
- Cholesterol, Blood Sugar, ECG Results
- Max Heart Rate, Exercise Angina, etc.

**Diabetes:**
- Pregnancies, Glucose, Blood Pressure
- Skin Thickness, Insulin, BMI
- Diabetes Pedigree Function, Age

**Breast Cancer:**
- Tumor measurements (radius, texture, perimeter)
- Area, smoothness, compactness
- Concavity, symmetry, fractal dimension

## Algorithms Implemented

| Algorithm | Type | Strengths |
|-----------|------|-----------|
| Logistic Regression | Linear | Interpretable, baseline |
| Decision Tree | Tree-based | Interpretable rules |
| Random Forest | Ensemble | High accuracy, robust |
| Gradient Boosting | Ensemble | Best performance |
| SVM | Kernel-based | Non-linear boundaries |
| KNN | Instance-based | Simple, effective |
| Naive Bayes | Probabilistic | Fast, probabilistic |

## Features

- Support for multiple disease datasets
- Comprehensive EDA with visualizations
- Multiple algorithm comparison
- Hyperparameter tuning with GridSearchCV
- Feature importance analysis
- Medical interpretation of results
- Patient prediction interface

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Train and Evaluate Models

```bash
python main.py
```

The program will prompt you to select a disease type:
- 1: Heart Disease
- 2: Diabetes
- 3: Breast Cancer

## Output Files

- `eda_{disease}.png` - Exploratory data analysis visualizations
- `model_comparison_{disease}.png` - Model performance comparison
- `feature_importance_{disease}.png` - Top feature rankings
- `model_summary.csv` - Summary metrics table

## Evaluation Metrics

- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value
- **Recall (Sensitivity)**: True positive rate (critical for medical diagnosis)
- **F1-Score**: Balance of precision and recall
- **ROC-AUC**: Discrimination ability

### Medical Interpretation

In medical diagnosis:
- **High Recall** is crucial (don't miss sick patients)
- **False Negatives** are more dangerous than False Positives
- Model selection should prioritize sensitivity

## Results

Expected performance varies by dataset:

| Dataset | Best Model | Accuracy | ROC-AUC |
|---------|------------|----------|---------|
| Heart Disease | Gradient Boosting | ~85% | ~0.90 |
| Diabetes | Random Forest | ~78% | ~0.83 |
| Breast Cancer | SVM | ~97% | ~0.99 |

## Project Structure

```
CodeAlpha_DiseasePrediction/
├── main.py              # Entry point with interactive menu
├── config.py            # Configuration settings
├── data_loader.py       # Dataset loading
├── preprocessing.py     # Data preprocessing
├── models.py            # ML models (Logistic Regression, SVM, RF, XGBoost)
├── visualization.py     # EDA and result visualizations
├── predictor.py         # Patient prediction functions
├── report.py            # Report generation
├── requirements.txt     # Dependencies
└── README.md            # Documentation
```

## Disclaimer

This model is for educational purposes only. It should NOT be used for actual medical diagnosis. Always consult healthcare professionals for medical decisions.

## Author

CodeAlpha Machine Learning Intern

## License

MIT License
