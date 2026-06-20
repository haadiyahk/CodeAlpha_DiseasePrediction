"""
Disease Prediction from Medical Data - Main Entry Point
========================================================
CodeAlpha Machine Learning Internship - Task 4

Run this file to execute the complete pipeline.

Usage:
    python main.py
"""

import warnings
warnings.filterwarnings('ignore')

# Import modules
from data_loader import load_data
from preprocessing import DataPreprocessor
from models import train_and_evaluate, get_best_model
from visualization import plot_eda, plot_model_comparison, plot_feature_importance
from report import generate_summary_report
from predictor import predict_patient, interpret_prediction


def select_disease_type():
    """Let user select disease type interactively."""
    print("\n" + "=" * 60)
    print("SELECT DISEASE TYPE")
    print("=" * 60)
    print("\n  1. Heart Disease")
    print("  2. Diabetes")
    print("  3. Breast Cancer")

    while True:
        choice = input("\nEnter your choice (1/2/3): ").strip()

        if choice == '1':
            return 'heart'
        elif choice == '2':
            return 'diabetes'
        elif choice == '3':
            return 'breast_cancer'
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


def main():
    """Main execution function."""

    print("=" * 60)
    print("DISEASE PREDICTION FROM MEDICAL DATA")
    print("CodeAlpha Machine Learning Internship")
    print("=" * 60)

    # Step 1: Select disease type
    disease_type = select_disease_type()

    # Step 2: Load data
    df = load_data(disease_type)

    # Step 2: Exploratory Data Analysis
    plot_eda(df, disease_type)

    # Step 3: Prepare data
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    feature_names = preprocessor.get_feature_names()

    # Step 4: Train and evaluate models
    results = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Step 5: Visualize results
    plot_model_comparison(results, y_test, disease_type)

    # Step 6: Feature importance
    plot_feature_importance(results, feature_names, disease_type)

    # Step 7: Generate report
    generate_summary_report(results)

    # Step 8: Demo prediction
    print("\n" + "-" * 40)
    print("DEMO: Predicting for a sample patient")
    print("-" * 40)

    sample_patient = X_test[0]
    prediction, probability = predict_patient(sample_patient, results, preprocessor)

    print(f"Prediction: {'Disease Risk' if prediction == 1 else 'Healthy'}")
    print(f"Disease Probability: {probability:.2%}")
    print(f"Actual Label: {'Disease' if y_test.iloc[0] == 1 else 'Healthy'}")
    print(f"\nInterpretation: {interpret_prediction(prediction, probability)}")

    # Completion message
    print("\n" + "=" * 60)
    print("DISEASE PREDICTION MODEL COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nRun again to test a different disease type.")


if __name__ == "__main__":
    main()
