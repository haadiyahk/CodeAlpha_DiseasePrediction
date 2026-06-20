"""
Data loading functions for different disease datasets
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from config import DATASETS


def load_data(disease_type='heart'):
    """
    Load dataset based on disease type.

    Args:
        disease_type: 'heart', 'diabetes', or 'breast_cancer'

    Returns:
        DataFrame with features and target
    """
    print("=" * 60)
    print(f"LOADING {disease_type.upper().replace('_', ' ')} DATASET")
    print("=" * 60)

    if disease_type == 'heart':
        df = _load_heart_disease()
    elif disease_type == 'diabetes':
        df = _load_diabetes()
    elif disease_type == 'breast_cancer':
        df = _load_breast_cancer()
    else:
        raise ValueError("Invalid disease type. Choose 'heart', 'diabetes', or 'breast_cancer'")

    print(f"\nDataset Shape: {df.shape}")
    print(f"Features: {df.shape[1] - 1}")
    print(f"Samples: {df.shape[0]}")

    return df


def _load_heart_disease():
    """Load Heart Disease dataset from UCI."""
    config = DATASETS['heart']

    print("Downloading Heart Disease Dataset...")
    df = pd.read_csv(config['url'], names=config['columns'], na_values='?')

    # Handle missing values
    df = df.dropna()

    # Convert target to binary (0 = no disease, 1 = disease)
    df['target'] = (df['target'] > 0).astype(int)

    return df


def _load_diabetes():
    """Load Pima Indians Diabetes dataset."""
    config = DATASETS['diabetes']

    print("Downloading Diabetes Dataset...")
    df = pd.read_csv(config['url'], names=config['columns'])

    # Replace 0 values with NaN for certain columns (they can't be 0)
    zero_columns = ['glucose', 'blood_pressure', 'skin_thickness', 'insulin', 'bmi']
    df[zero_columns] = df[zero_columns].replace(0, np.nan)

    # Fill NaN with median
    df.fillna(df.median(), inplace=True)

    return df


def _load_breast_cancer():
    """Load Breast Cancer Wisconsin dataset."""
    print("Loading Breast Cancer Dataset...")

    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    return df
