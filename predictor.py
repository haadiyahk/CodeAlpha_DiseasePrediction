"""
Prediction utilities for new patients
"""

import numpy as np


def predict_patient(patient_data, results, preprocessor):
    """
    Predict disease risk for a new patient.

    Args:
        patient_data: Array or list of patient features
        results: Dictionary of trained model results
        preprocessor: Fitted DataPreprocessor instance

    Returns:
        Tuple of (prediction, probability)
    """
    # Get best model
    best_model_name = max(results, key=lambda x: results[x]['f1_score'])
    model = results[best_model_name]['model']

    # Prepare input
    patient_array = np.array(patient_data).reshape(1, -1)
    patient_scaled = preprocessor.transform(patient_array)

    # Predict
    prediction = model.predict(patient_scaled)[0]
    probability = model.predict_proba(patient_scaled)[0][1]

    return prediction, probability


def interpret_prediction(prediction, probability):
    """
    Provide human-readable interpretation of prediction.
    """
    if prediction == 1:
        risk_level = "HIGH" if probability > 0.7 else "MODERATE"
        return f"Disease Risk ({risk_level}): {probability:.1%}"
    else:
        return f"Healthy: {1 - probability:.1%} confidence"
