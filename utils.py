import pandas as pd
import streamlit as st
import joblib
import numpy as np


@st.cache_resource(show_spinner=False)
def load_artifact(model_path: str):
    """Load a trained model artifact (pipeline + encoders + metadata)."""
    return joblib.load(model_path)


def build_input_frame(feature_names, raw_values, feature_encoders):
    """
    Turn the raw values collected from Streamlit widgets into a single-row
    DataFrame with the exact column names/order the pipeline was trained on.

    Fix: predicting on a plain numpy array (as the original app.py did)
    works, but throws away column names, which (a) triggers sklearn's
    "X does not have valid feature names" warning and (b) is what made it
    impossible to correctly route categorical columns through their saved
    encoders. Building a proper DataFrame here fixes both.
    """
    row = dict(zip(feature_names, raw_values))
    df = pd.DataFrame([row], columns=feature_names)

    for col, encoder in feature_encoders.items():
        if col not in df.columns:
            continue
        raw_val = str(df.at[0, col])
        classes = list(encoder.classes_)
        if raw_val in classes:
            df[col] = encoder.transform([raw_val])
        else:
            # Unseen category at inference time: fall back to the most
            # common training class rather than crashing the app.
            df[col] = encoder.transform([classes[0]])

    return df


def predict_risk(artifact, feature_names, raw_values):
    """
    Run inference and return (probability_percent, model_accuracy).

    Fix: uses np.sum() on artifact["positive_index"] so it works seamlessly for 
    both scalar binary indices (e.g. 1) and list/array multi-class indices (e.g. [1, 2, 3, 4]).
    """
    df = build_input_frame(feature_names, raw_values, artifact["feature_encoders"])
    proba = artifact["pipeline"].predict_proba(df)[0]
    positive_index = artifact.get("positive_index", 1)
    
    # Using np.sum handles both single int indices and multi-class list/array indices cleanly
    risk_pct = float(np.sum(proba[positive_index])) * 100
    return risk_pct, artifact.get("accuracy")