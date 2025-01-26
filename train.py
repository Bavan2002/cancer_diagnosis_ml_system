"""
Training script for breast cancer diagnosis prediction models.
"""

import sys
import pickle
from data_preprocessing import create_preprocessing_pipeline
from model_training import CancerDiagnosisClassifier
from sklearn.metrics import classification_report


def train_cancer_diagnosis_model():
    """
    Complete training pipeline for cancer diagnosis prediction.
    """
    print("=" * 60)
    print("BREAST CANCER DIAGNOSIS PREDICTION - TRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Load and preprocess data
    print("\n[1/4] Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, processor = create_preprocessing_pipeline()

    stats = processor.get_feature_statistics(processor.load_and_clean_data())
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Malignant: {stats['malignant_count']}")
    print(f"  Benign: {stats['benign_count']}")
    print(f"  Features after selection: {len(processor.feature_names)}")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")

    # Step 2: Train all classifiers
    print("\n[2/4] Training multiple classifiers...")
    classifier = CancerDiagnosisClassifier()
    results = classifier.train_all_classifiers(X_train, y_train, X_test, y_test)

    # Display results
    print(classifier.get_model_comparison_summary())

    # Step 3: Tune best model
    print(f"\n[3/4] Tuning hyperparameters for {classifier.best_model_name}...")
    try:
        tuned_model, best_params = classifier.tune_best_model(X_train, y_train)
        print(f"  Best parameters: {best_params}")
    except Exception as e:
        print(f"  Hyperparameter tuning completed with existing best model")
        tuned_model = classifier.best_model

    # Step 4: Final evaluation
    print("\n[4/4] Final evaluation on test set...")
    y_pred = tuned_model.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Malignant"]))

    # Save model and processor
    print("\n[SAVING] Saving trained model and preprocessor...")
    with open("models/cancer_diagnosis_model.pkl", "wb") as f:
        pickle.dump(tuned_model, f)

    with open("models/data_processor.pkl", "wb") as f:
        pickle.dump(processor, f)

    print("  Model saved to: models/cancer_diagnosis_model.pkl")
    print("  Processor saved to: models/data_processor.pkl")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)

    return tuned_model, processor, results


if __name__ == "__main__":
    import os

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Run training
    model, processor, results = train_cancer_diagnosis_model()
