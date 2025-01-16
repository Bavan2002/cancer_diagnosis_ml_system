"""
Data preprocessing utilities for cancer diagnosis prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class CancerDataProcessor:
    """Handles data loading, cleaning, and preprocessing for breast cancer dataset."""

    def __init__(self, data_path="data/data.csv"):
        """
        Initialize the data processor.

        Args:
            data_path: Path to the CSV file containing cancer data
        """
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.feature_names = None

    def load_and_clean_data(self):
        """
        Load dataset and perform initial cleaning.

        Returns:
            Cleaned pandas DataFrame
        """
        df = pd.read_csv(self.data_path)

        # Remove unnecessary columns
        columns_to_drop = ["id", "Unnamed: 32"]
        df = df.drop([col for col in columns_to_drop if col in df.columns], axis=1)

        # Handle any missing values
        df = df.dropna()

        return df

    def encode_target(self, df):
        """
        Encode diagnosis target variable (M=1, B=0).

        Args:
            df: DataFrame containing 'diagnosis' column

        Returns:
            DataFrame with encoded diagnosis
        """
        df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
        return df

    def select_features(self, df, correlation_threshold=0.85):
        """
        Remove highly correlated features to reduce multicollinearity.

        Args:
            df: DataFrame with features
            correlation_threshold: Threshold above which to drop correlated features

        Returns:
            DataFrame with selected features
        """
        # Separate features and target
        X = df.drop("diagnosis", axis=1)
        y = df["diagnosis"]

        # Calculate correlation matrix
        correlation_matrix = X.corr().abs()

        # Find features to drop
        upper_triangle = correlation_matrix.where(
            np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
        )

        features_to_drop = [
            column
            for column in upper_triangle.columns
            if any(upper_triangle[column] > correlation_threshold)
        ]

        # Drop highly correlated features
        X_selected = X.drop(features_to_drop, axis=1)
        self.feature_names = X_selected.columns.tolist()

        return X_selected, y

    def prepare_train_test_split(self, X, y, test_size=0.25, random_state=42):
        """
        Split data into training and testing sets with standardization.

        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility

        Returns:
            X_train, X_test, y_train, y_test (scaled)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Standardize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test

    def get_feature_statistics(self, df):
        """
        Calculate summary statistics for the dataset.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary containing statistics
        """
        stats = {
            "total_samples": len(df),
            "malignant_count": (df["diagnosis"] == 1).sum()
            if "diagnosis" in df.columns
            else 0,
            "benign_count": (df["diagnosis"] == 0).sum()
            if "diagnosis" in df.columns
            else 0,
            "feature_count": len(df.columns) - 1
            if "diagnosis" in df.columns
            else len(df.columns),
            "missing_values": df.isnull().sum().sum(),
        }
        return stats


def create_preprocessing_pipeline(data_path="data/data.csv"):
    """
    Complete preprocessing pipeline from raw data to train/test split.

    Args:
        data_path: Path to raw CSV data

    Returns:
        X_train, X_test, y_train, y_test, processor
    """
    processor = CancerDataProcessor(data_path)

    # Load and clean
    df = processor.load_and_clean_data()

    # Encode target
    df = processor.encode_target(df)

    # Feature selection
    X, y = processor.select_features(df, correlation_threshold=0.85)

    # Train-test split with scaling
    X_train, X_test, y_train, y_test = processor.prepare_train_test_split(X, y)

    return X_train, X_test, y_train, y_test, processor
