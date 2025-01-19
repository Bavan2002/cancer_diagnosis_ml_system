"""
Visualization utilities for cancer diagnosis prediction analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc


def plot_feature_correlations(df, save_path="visualizations/feature_correlations.png"):
    """
    Plot correlation heatmap of features.

    Args:
        df: DataFrame with features
        save_path: Path to save the plot
    """
    plt.figure(figsize=(12, 10))

    # Calculate correlations
    corr_matrix = df.corr()

    # Create heatmap
    sns.heatmap(
        corr_matrix, annot=False, cmap="coolwarm", center=0, square=True, linewidths=0.5
    )

    plt.title("Feature Correlation Matrix", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Correlation plot saved to {save_path}")


def plot_confusion_matrix(
    y_true, y_pred, save_path="visualizations/confusion_matrix.png"
):
    """
    Plot confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"],
    )

    plt.title("Confusion Matrix", fontsize=16, fontweight="bold")
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved to {save_path}")


def plot_model_comparison(results, save_path="visualizations/model_comparison.png"):
    """
    Plot comparison of different models.

    Args:
        results: Dictionary with model results
        save_path: Path to save the plot
    """
    models = list(results.keys())
    accuracies = [results[m]["accuracy"] for m in models]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(models)), accuracies, color="steelblue", edgecolor="black")

    # Add value labels on bars
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{acc:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.xlabel("Model", fontsize=12, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
    plt.title("Model Performance Comparison", fontsize=16, fontweight="bold")
    plt.xticks(
        range(len(models)),
        [m.replace("_", " ").title() for m in models],
        rotation=45,
        ha="right",
    )
    plt.ylim(0.9, 1.0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Model comparison saved to {save_path}")


def plot_roc_curves(results, X_test, y_test, save_path="visualizations/roc_curves.png"):
    """
    Plot ROC curves for all models.

    Args:
        results: Dictionary with trained models
        X_test: Test features
        y_test: Test labels
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 8))

    for name, result in results.items():
        model = result["model"]

        if hasattr(model, "predict_proba"):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)

            plt.plot(
                fpr,
                tpr,
                label=f"{name.replace('_', ' ').title()} (AUC = {roc_auc:.3f})",
                linewidth=2,
            )

    plt.plot([0, 1], [0, 1], "k--", linewidth=2, label="Random Classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12, fontweight="bold")
    plt.ylabel("True Positive Rate", fontsize=12, fontweight="bold")
    plt.title("ROC Curves - Model Comparison", fontsize=16, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"ROC curves saved to {save_path}")


def plot_feature_importance(
    model, feature_names, save_path="visualizations/feature_importance.png"
):
    """
    Plot feature importance for tree-based models.

    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        save_path: Path to save the plot
    """
    if not hasattr(model, "feature_importances_"):
        print("Model does not have feature importance attribute")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(12, 8))
    plt.barh(
        range(len(importances)), importances[indices], color="teal", edgecolor="black"
    )
    plt.yticks(range(len(importances)), [feature_names[i] for i in indices])
    plt.xlabel("Feature Importance", fontsize=12, fontweight="bold")
    plt.ylabel("Features", fontsize=12, fontweight="bold")
    plt.title("Feature Importance Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Feature importance plot saved to {save_path}")


def generate_all_visualizations(processor, results, X_test, y_test, best_model):
    """
    Generate all visualization plots.

    Args:
        processor: Data processor with feature information
        results: Training results dictionary
        X_test: Test features
        y_test: Test labels
        best_model: Best performing model
    """
    import os

    os.makedirs("visualizations", exist_ok=True)

    print("\nGenerating visualizations...")

    # Load original data for correlation plot
    df = processor.load_and_clean_data()
    df = processor.encode_target(df)
    X, y = processor.select_features(df)

    plot_feature_correlations(X)
    plot_model_comparison(results)
    plot_roc_curves(results, X_test, y_test)

    # Confusion matrix for best model
    y_pred = best_model.predict(X_test)
    plot_confusion_matrix(y_test, y_pred)

    # Feature importance if applicable
    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model, processor.feature_names)

    print("All visualizations generated successfully!")
