"""
Data preprocessing and preparation utilities
"""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import TEST_SIZE, RANDOM_STATE


class DataPreprocessor:
    """Handles data preprocessing and scaling."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None

    def prepare_data(self, df):
        """
        Prepare data for model training.

        Args:
            df: DataFrame with features and target

        Returns:
            X_train, X_test, y_train, y_test (scaled)
        """
        print("\nPreparing data for training...")

        X = df.drop('target', axis=1)
        y = df['target']

        self.feature_names = X.columns

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print(f"Training samples: {X_train.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def get_feature_names(self):
        """Return feature names."""
        return self.feature_names

    def transform(self, data):
        """Scale new data using fitted scaler."""
        return self.scaler.transform(data)
