"""
Machine learning models for breast cancer diagnosis prediction.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
import numpy as np


class CancerDiagnosisClassifier:
    """Ensemble of classifiers for breast cancer diagnosis prediction."""

    def __init__(self):
        """Initialize multiple classifiers for comparison."""
        self.classifiers = {
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
            "knn": KNeighborsClassifier(n_neighbors=10),
            "random_forest": RandomForestClassifier(n_estimators=500, random_state=42),
            "lda": LinearDiscriminantAnalysis(),
            "qda": QuadraticDiscriminantAnalysis(),
            "svm": SVC(kernel="rbf", probability=True, random_state=42),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=100, random_state=42
            ),
        }
        self.best_model = None
        self.best_model_name = None
        self.training_results = {}

    def train_all_classifiers(self, X_train, y_train, X_test, y_test):
        """
        Train all classifiers and compare performance.

        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary containing results for each classifier
        """
        results = {}

        for name, classifier in self.classifiers.items():
            # Train model
            classifier.fit(X_train, y_train)

            # Make predictions
            y_pred = classifier.predict(X_test)
            y_pred_proba = (
                classifier.predict_proba(X_test)[:, 1]
                if hasattr(classifier, "predict_proba")
                else None
            )

            # Calculate metrics
            results[name] = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1_score": f1_score(y_test, y_pred),
                "roc_auc": roc_auc_score(y_test, y_pred_proba)
                if y_pred_proba is not None
                else None,
                "confusion_matrix": confusion_matrix(y_test, y_pred),
                "model": classifier,
            }

            # Cross-validation score
            cv_scores = cross_val_score(
                classifier, X_train, y_train, cv=5, scoring="accuracy"
            )
            results[name]["cv_mean"] = cv_scores.mean()
            results[name]["cv_std"] = cv_scores.std()

        self.training_results = results

        # Select best model based on accuracy
        best_name = max(results, key=lambda x: results[x]["accuracy"])
        self.best_model_name = best_name
        self.best_model = results[best_name]["model"]

        return results

    def tune_best_model(self, X_train, y_train):
        """
        Perform hyperparameter tuning on the best performing model.

        Args:
            X_train: Training features
            y_train: Training labels

        Returns:
            Tuned model with best parameters
        """
        if self.best_model_name == "lda":
            param_grid = {
                "solver": ["svd", "lsqr", "eigen"],
                "tol": [0.0001, 0.001, 0.01],
            }
            base_model = LinearDiscriminantAnalysis()

        elif self.best_model_name == "random_forest":
            param_grid = {
                "n_estimators": [100, 300, 500],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5, 10],
            }
            base_model = RandomForestClassifier(random_state=42)

        elif self.best_model_name == "logistic_regression":
            param_grid = {
                "C": [0.001, 0.01, 0.1, 1, 10],
                "penalty": ["l2"],
                "solver": ["lbfgs", "liblinear"],
            }
            base_model = LogisticRegression(max_iter=1000, random_state=42)

        else:
            # Return existing best model if no tuning parameters defined
            return self.best_model

        # Perform grid search
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)

        # Update best model
        self.best_model = grid_search.best_estimator_

        return grid_search.best_estimator_, grid_search.best_params_

    def predict(self, X):
        """
        Make predictions using the best model.

        Args:
            X: Feature matrix

        Returns:
            Predictions (0=Benign, 1=Malignant)
        """
        if self.best_model is None:
            raise ValueError(
                "No model has been trained yet. Call train_all_classifiers first."
            )

        return self.best_model.predict(X)

    def predict_proba(self, X):
        """
        Get prediction probabilities.

        Args:
            X: Feature matrix

        Returns:
            Probability scores for each class
        """
        if self.best_model is None:
            raise ValueError("No model has been trained yet.")

        if hasattr(self.best_model, "predict_proba"):
            return self.best_model.predict_proba(X)
        else:
            return None

    def get_model_comparison_summary(self):
        """
        Generate summary of all model performances.

        Returns:
            Formatted string with model comparison
        """
        if not self.training_results:
            return "No models have been trained yet."

        summary = "\n=== Model Performance Comparison ===\n\n"

        for name, results in sorted(
            self.training_results.items(), key=lambda x: x[1]["accuracy"], reverse=True
        ):
            summary += f"{name.upper()}:\n"
            summary += f"  Accuracy: {results['accuracy']:.4f}\n"
            summary += f"  Precision: {results['precision']:.4f}\n"
            summary += f"  Recall: {results['recall']:.4f}\n"
            summary += f"  F1-Score: {results['f1_score']:.4f}\n"
            summary += (
                f"  CV Mean: {results['cv_mean']:.4f} (+/- {results['cv_std']:.4f})\n"
            )
            if results["roc_auc"]:
                summary += f"  ROC-AUC: {results['roc_auc']:.4f}\n"
            summary += "\n"

        summary += f"Best Model: {self.best_model_name.upper()}\n"

        return summary
