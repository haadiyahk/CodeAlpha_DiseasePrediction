"""
Machine Learning models for disease prediction
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from config import RANDOM_STATE, CV_FOLDS, PARAM_GRIDS

# Try to import XGBoost
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def get_models():
    """
    Initialize all classification models.
    Includes: Logistic Regression, SVM, Random Forest, XGBoost (as per task requirements)

    Returns:
        Dictionary of model name -> model instance
    """
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'SVM': SVC(probability=True, random_state=RANDOM_STATE, kernel='rbf'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }

    # Add XGBoost if available (required by task)
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            verbosity=0
        )
    else:
        print("Note: XGBoost not installed. Using Gradient Boosting instead.")
        print("To install XGBoost: pip install xgboost")
        models['Gradient Boosting'] = GradientBoostingClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        )

    return models


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Train all models and evaluate performance.

    Returns:
        Dictionary of results for each model
    """
    print("\n" + "=" * 60)
    print("TRAINING AND EVALUATING MODELS")
    print("=" * 60)

    models = get_models()
    results = {}

    for name, model in models.items():
        print(f"\n{'─' * 40}")
        print(f"Training {name}...")

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring='accuracy')

        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        # Print metrics
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {roc_auc:.4f}")
        print(f"  CV Score:  {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    return results


def get_best_model(results):
    """Get the best model based on F1-Score."""
    return max(results, key=lambda x: results[x]['f1_score'])


def hyperparameter_tuning(X_train, y_train, model_name='Random Forest'):
    """
    Perform hyperparameter tuning for a model.

    Returns:
        Best estimator after tuning
    """
    print(f"\n{'=' * 60}")
    print(f"HYPERPARAMETER TUNING - {model_name}")
    print(f"{'=' * 60}")

    if model_name not in PARAM_GRIDS:
        print(f"Tuning not implemented for {model_name}")
        return None

    if model_name == 'Random Forest':
        model = RandomForestClassifier(random_state=RANDOM_STATE)
    elif model_name == 'XGBoost' and XGBOOST_AVAILABLE:
        model = XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss', verbosity=0)
    elif model_name == 'Gradient Boosting':
        model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    else:
        print(f"Model {model_name} not available for tuning")
        return None

    grid_search = GridSearchCV(
        model,
        PARAM_GRIDS[model_name],
        cv=CV_FOLDS,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best CV Score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_
