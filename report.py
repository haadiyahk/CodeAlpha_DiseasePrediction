"""
Report generation utilities
"""

import pandas as pd


def generate_summary_report(results):
    """
    Generate and print summary report of all models.

    Returns:
        Summary DataFrame
    """
    print("\n" + "=" * 60)
    print("SUMMARY REPORT")
    print("=" * 60)

    # Create summary DataFrame
    summary_data = []
    for name, result in results.items():
        summary_data.append({
            'Model': name,
            'Accuracy': f"{result['accuracy']:.4f}",
            'Precision': f"{result['precision']:.4f}",
            'Recall': f"{result['recall']:.4f}",
            'F1-Score': f"{result['f1_score']:.4f}",
            'ROC-AUC': f"{result['roc_auc']:.4f}",
            'CV Score': f"{result['cv_mean']:.4f}"
        })

    summary_df = pd.DataFrame(summary_data)
    print("\n", summary_df.to_string(index=False))

    # Best model
    best_model = max(results, key=lambda x: results[x]['f1_score'])
    print(f"\n{'─' * 40}")
    print(f"BEST MODEL: {best_model}")
    print(f"F1-Score: {results[best_model]['f1_score']:.4f}")
    print(f"ROC-AUC: {results[best_model]['roc_auc']:.4f}")

    # Medical interpretation
    print(f"\n{'─' * 40}")
    print("MEDICAL INTERPRETATION:")
    print(f"  - Recall (Sensitivity): {results[best_model]['recall']:.2%}")
    print("    (Ability to correctly identify patients WITH disease)")
    print(f"  - Precision: {results[best_model]['precision']:.2%}")
    print("    (Accuracy of positive predictions)")

    # Save summary
    summary_df.to_csv('model_summary.csv', index=False)
    print("\nSummary saved to 'model_summary.csv'")

    return summary_df
