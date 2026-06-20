"""
Visualization functions for EDA and model results
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_eda(df, disease_type='disease'):
    """
    Perform and visualize exploratory data analysis.
    """
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Print basic statistics
    print("\nDataset Info:")
    print(f"Shape: {df.shape}")
    print(f"\nTarget Distribution:")
    print(df['target'].value_counts())
    print(f"\nClass Balance: {df['target'].value_counts(normalize=True).values}")
    print(f"\nMissing Values: {df.isnull().sum().sum()}")

    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. Target distribution
    ax1 = axes[0, 0]
    colors = ['#2ecc71', '#e74c3c']
    df['target'].value_counts().plot(kind='bar', ax=ax1, color=colors)
    ax1.set_title('Target Distribution', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Class (0=Healthy, 1=Disease)')
    ax1.set_ylabel('Count')
    ax1.set_xticklabels(['Healthy', 'Disease'], rotation=0)

    # 2. Correlation heatmap
    ax2 = axes[0, 1]
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:10]
    corr_matrix = df[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax2,
               fmt='.2f', annot_kws={'size': 8})
    ax2.set_title('Feature Correlations (Top 10)', fontsize=12, fontweight='bold')

    # 3. Box plot
    ax3 = axes[1, 0]
    if 'age' in df.columns:
        df.boxplot(column='age', by='target', ax=ax3)
        ax3.set_title('Age Distribution by Target', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Target')
        plt.suptitle('')

    # 4. Feature distribution
    ax4 = axes[1, 1]
    numeric_features = df.select_dtypes(include=[np.number]).columns
    feature_to_plot = 'age' if 'age' in numeric_features else numeric_features[0]
    for target in [0, 1]:
        df[df['target'] == target][feature_to_plot].hist(
            alpha=0.6, ax=ax4, bins=20, label=f'Target {target}'
        )
    ax4.set_title(f'{feature_to_plot.title()} Distribution', fontsize=12, fontweight='bold')
    ax4.legend(['Healthy', 'Disease'])
    ax4.set_xlabel(feature_to_plot)

    plt.tight_layout()
    filename = f'eda_{disease_type}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"EDA visualizations saved to '{filename}'")


def plot_model_comparison(results, y_test, disease_type='disease'):
    """
    Visualize model comparison results.
    """
    print("\nGenerating comparison visualizations...")

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    model_names = list(results.keys())

    # 1. Metrics Comparison
    ax1 = axes[0, 0]
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    x = np.arange(len(model_names))
    width = 0.15

    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in model_names]
        ax1.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())

    ax1.set_xlabel('Models')
    ax1.set_ylabel('Score')
    ax1.set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
    ax1.set_xticks(x + width * 2)
    ax1.set_xticklabels(model_names, rotation=45, ha='right')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.set_ylim([0, 1.1])

    # 2. ROC Curves
    ax2 = axes[0, 1]
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        ax2.plot(fpr, tpr, label=f"{name} (AUC={result['roc_auc']:.3f})")

    ax2.plot([0, 1], [0, 1], 'k--', label='Random')
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curves', fontsize=12, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=8)

    # 3. Confusion Matrix for Best Model
    ax3 = axes[1, 0]
    best_model = max(results, key=lambda x: results[x]['f1_score'])
    cm = confusion_matrix(y_test, results[best_model]['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
               xticklabels=['Healthy', 'Disease'],
               yticklabels=['Healthy', 'Disease'])
    ax3.set_title(f'Confusion Matrix - {best_model}', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Predicted')
    ax3.set_ylabel('Actual')

    # 4. Cross-Validation Scores
    ax4 = axes[1, 1]
    cv_means = [results[name]['cv_mean'] for name in model_names]
    cv_stds = [results[name]['cv_std'] for name in model_names]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(model_names)))

    bars = ax4.bar(range(len(model_names)), cv_means, yerr=cv_stds, capsize=5, color=colors)
    ax4.set_xticks(range(len(model_names)))
    ax4.set_xticklabels(model_names, rotation=45, ha='right')
    ax4.set_ylabel('Cross-Validation Accuracy')
    ax4.set_title('Cross-Validation Scores', fontsize=12, fontweight='bold')
    ax4.set_ylim([0, 1])

    for bar, mean in zip(bars, cv_means):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    filename = f'model_comparison_{disease_type}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Model comparison saved to '{filename}'")


def plot_feature_importance(results, feature_names, disease_type='disease'):
    """
    Plot feature importance from Random Forest.
    """
    print("\nAnalyzing feature importance...")

    rf_model = results['Random Forest']['model']
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]

    plt.figure(figsize=(10, 8))
    plt.title('Top 15 Feature Importances (Random Forest)', fontsize=12, fontweight='bold')
    plt.barh(range(len(indices)), importances[indices], color='steelblue')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    filename = f'feature_importance_{disease_type}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Feature importance saved to '{filename}'")
