"""
Streamlit web application for breast cancer diagnosis prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os


def load_models():
    """Load trained model and preprocessor."""
    try:
        with open("models/cancer_diagnosis_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("models/data_processor.pkl", "rb") as f:
            processor = pickle.load(f)
        return model, processor
    except FileNotFoundError:
        st.error("Model files not found. Please run train.py first.")
        return None, None


def create_feature_inputs():
    """Create input fields for all features."""
    st.sidebar.header("Cell Nuclei Measurements")

    features = {}

    # Mean features
    st.sidebar.subheader("Mean Values")
    features["radius_mean"] = st.sidebar.slider("Radius Mean", 5.0, 30.0, 14.0)
    features["texture_mean"] = st.sidebar.slider("Texture Mean", 5.0, 40.0, 19.0)
    features["perimeter_mean"] = st.sidebar.slider("Perimeter Mean", 40.0, 200.0, 92.0)
    features["area_mean"] = st.sidebar.slider("Area Mean", 100.0, 2500.0, 655.0)
    features["smoothness_mean"] = st.sidebar.slider("Smoothness Mean", 0.05, 0.20, 0.10)
    features["compactness_mean"] = st.sidebar.slider(
        "Compactness Mean", 0.01, 0.35, 0.10
    )
    features["concavity_mean"] = st.sidebar.slider("Concavity Mean", 0.0, 0.45, 0.09)
    features["concave_points_mean"] = st.sidebar.slider(
        "Concave Points Mean", 0.0, 0.20, 0.05
    )
    features["symmetry_mean"] = st.sidebar.slider("Symmetry Mean", 0.10, 0.35, 0.18)
    features["fractal_dimension_mean"] = st.sidebar.slider(
        "Fractal Dimension Mean", 0.04, 0.10, 0.06
    )

    return features


def main():
    """Main application function."""
    st.set_page_config(
        page_title="Cancer Diagnosis Predictor", page_icon="", layout="wide"
    )

    st.title("Breast Cancer Diagnosis Prediction System")
    st.markdown("""
    This application uses machine learning to predict whether a breast mass is **Benign** or **Malignant** 
    based on cell nuclei characteristics extracted from digitized images of fine needle aspirate (FNA).
    """)

    # Load models
    model, processor = load_models()

    if model is None or processor is None:
        st.warning("Please train the model first by running: python train.py")
        return

    # Create two columns
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("Input Methods")

        input_method = st.radio(
            "Choose input method:", ["Manual Input", "Upload CSV File"]
        )

        if input_method == "Manual Input":
            features = create_feature_inputs()

            if st.button("Predict Diagnosis", type="primary"):
                # Create DataFrame
                input_df = pd.DataFrame([features])

                # Make prediction
                try:
                    # Scale input
                    input_scaled = processor.scaler.transform(
                        input_df[processor.feature_names]
                    )

                    prediction = model.predict(input_scaled)[0]
                    proba = (
                        model.predict_proba(input_scaled)[0]
                        if hasattr(model, "predict_proba")
                        else None
                    )

                    # Display result
                    st.success("Prediction Complete!")

                    diagnosis = "Malignant" if prediction == 1 else "Benign"
                    color = "red" if prediction == 1 else "green"

                    st.markdown(f"### Diagnosis: :{color}[{diagnosis}]")

                    if proba is not None:
                        st.write(f"Confidence: {proba[prediction] * 100:.2f}%")
                        st.write(f"- Benign probability: {proba[0] * 100:.2f}%")
                        st.write(f"- Malignant probability: {proba[1] * 100:.2f}%")

                    if prediction == 1:
                        st.warning(
                            "This prediction indicates a malignant tumor. Please consult with a medical professional immediately."
                        )
                    else:
                        st.info(
                            "This prediction indicates a benign tumor. However, medical consultation is still recommended."
                        )

                except Exception as e:
                    st.error(f"Error during prediction: {str(e)}")

        else:  # CSV Upload
            st.write(
                "Upload a CSV file with patient measurements for batch prediction."
            )

            uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    st.write("Data Preview:")
                    st.dataframe(df.head())

                    if st.button("Predict for All Samples", type="primary"):
                        # Prepare data
                        X = df[processor.feature_names]
                        X_scaled = processor.scaler.transform(X)

                        # Make predictions
                        predictions = model.predict(X_scaled)
                        probabilities = (
                            model.predict_proba(X_scaled)
                            if hasattr(model, "predict_proba")
                            else None
                        )

                        # Add results to dataframe
                        df["Prediction"] = [
                            "Malignant" if p == 1 else "Benign" for p in predictions
                        ]

                        if probabilities is not None:
                            df["Benign_Probability"] = probabilities[:, 0]
                            df["Malignant_Probability"] = probabilities[:, 1]

                        st.success("Predictions Complete!")
                        st.dataframe(df)

                        # Download button
                        csv = df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "Download Results",
                            csv,
                            "predictions.csv",
                            "text/csv",
                            key="download-csv",
                        )

                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")

    with col2:
        st.header("About")
        st.markdown("""
        **Features Used:**
        - Radius
        - Texture
        - Perimeter
        - Area
        - Smoothness
        - Compactness
        - Concavity
        - Concave Points
        - Symmetry
        - Fractal Dimension
        
        **Model Performance:**
        - Accuracy: >97%
        - Multiple algorithms tested
        - Best model selected automatically
        
        **Important Note:**
        This tool is for educational purposes only 
        and should not replace professional medical diagnosis.
        """)


if __name__ == "__main__":
    main()
