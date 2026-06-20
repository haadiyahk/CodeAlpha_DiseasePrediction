"""
Configuration settings for Disease Prediction Model
"""

# Dataset URLs
DATASETS = {
    'heart': {
        'url': 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data',
        'columns': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                   'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    },
    'diabetes': {
        'url': 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv',
        'columns': ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness',
                   'insulin', 'bmi', 'diabetes_pedigree', 'age', 'target']
    },
    'breast_cancer': {
        'url': None,  # Uses sklearn built-in dataset
        'columns': None
    }
}

# Model hyperparameters for tuning
PARAM_GRIDS = {
    'Random Forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'XGBoost': {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2]
    },
    'Gradient Boosting': {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2]
    }
}

# Random seed for reproducibility
RANDOM_STATE = 42

# Test split ratio
TEST_SIZE = 0.2

# Cross-validation folds
CV_FOLDS = 5
