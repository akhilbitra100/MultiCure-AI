"""
config.py — Single source of truth for MultiCure AI.

Each disease entry now carries a bit more metadata than before:

  - "positive_class": the raw label value (in the original CSV) that means
    "at risk / disease present". train_all.py resolves this to the correct
    probability-column index at train time instead of assuming index 1,
    which silently broke for any target that wasn't already 0/1 with 1=positive.
    Can also be a LIST of labels for multi-class risk staging (e.g. CKD's
    Low/Moderate/High/Severe vs. No_Disease) — their probabilities get summed.
  - "color": accent color used to theme that module's page.
  - "description": one-line blurb shown on the Home dashboard card.
"""

DISEASE_CONFIG = {
    "Heart Disease": {
        "model_path": "models/heart_model.pkl",
        "dataset_path": "datasets/heart.csv",
        "target_col": "target",
        "positive_class": 1,
        "icon": "❤️",
        "color": "#ef4444",
        "description": "Assess cardiovascular risk from vitals and clinical markers.",
        "features": [
            {"name": "age", "label": "Age (Years)", "type": "number", "min": 1, "max": 120, "default": 50},
            {"name": "chest pain type", "label": "Chest Pain Type (1-4)", "type": "select", "options": [1, 2, 3, 4]},
            {"name": "resting bp s", "label": "Resting Blood Pressure (mm Hg)", "type": "number", "min": 80, "max": 220, "default": 120},
            {"name": "cholesterol", "label": "Serum Cholesterol (mg/dl)", "type": "number", "min": 100, "max": 600, "default": 200},
            {"name": "fasting blood sugar", "label": "Fasting Blood Sugar > 120 mg/dl (1: True, 0: False)", "type": "select", "options": [0, 1]},
            {"name": "max heart rate", "label": "Max Heart Rate Achieved", "type": "number", "min": 60, "max": 220, "default": 150}
        ]
    },
    "Diabetes": {
        "model_path": "models/diabetes_model.pkl",
        "dataset_path": "datasets/diabetes.csv",
        "target_col": "Outcome",
        "positive_class": 1,
        "icon": "🩸",
        "color": "#f59e0b",
        "description": "Estimate diabetes likelihood from glucose and lipid panels.",
        "requires_derived_target": {
            "source_col": "glyhb",
            "threshold": 6.5
        },
        "features": [
            {"name": "age", "label": "Age (Years)", "type": "number", "min": 1, "max": 120, "default": 30},
            {"name": "stab.glu", "label": "Stabilized Glucose (mg/dL)", "type": "number", "min": 50, "max": 400, "default": 100},
            {"name": "chol", "label": "Cholesterol (mg/dL)", "type": "number", "min": 100, "max": 500, "default": 200},
            {"name": "hdl", "label": "HDL Cholesterol (mg/dL)", "type": "number", "min": 10, "max": 120, "default": 50},
            {"name": "bp.1s", "label": "Systolic Blood Pressure (mm Hg)", "type": "number", "min": 70, "max": 220, "default": 120}
        ]
    },
    "Parkinson's Disease": {
        "model_path": "models/parkinsons_model.pkl",
        "dataset_path": "datasets/parkinsons.csv",
        "target_col": "status",
        "positive_class": 1,
        "icon": "🧠",
        "color": "#8b5cf6",
        "description": "Detect Parkinson's indicators from vocal frequency biomarkers.",
        "features": [
            {"name": "MDVP:Fo(Hz)", "label": "Average Vocal Frequency (Hz)", "type": "float", "min": 80.0, "max": 260.0, "default": 150.0},
            {"name": "MDVP:Fhi(Hz)", "label": "Maximum Vocal Frequency (Hz)", "type": "float", "min": 100.0, "max": 600.0, "default": 200.0},
            {"name": "MDVP:Jitter(%)", "label": "Vocal Frequency Jitter (%)", "type": "float", "min": 0.001, "max": 0.050, "default": 0.006},
            {"name": "MDVP:Shimmer", "label": "Vocal Amplitude Shimmer", "type": "float", "min": 0.005, "max": 0.150, "default": 0.030},
            {"name": "NHR", "label": "Noise-to-Harmonics Ratio", "type": "float", "min": 0.0001, "max": 0.400, "default": 0.020},
            {"name": "HNR", "label": "Harmonics-to-Noise Ratio (dB)", "type": "float", "min": 8.0, "max": 40.0, "default": 22.0}
        ]
    },
    "Chronic Kidney Disease": {
        "model_path": "models/kidney_model.pkl",
        "dataset_path": "datasets/kidney.csv",
        "target_col": "Target",
        "positive_class": ["Low_Risk", "Moderate_Risk", "High_Risk", "Severe_Disease"],
        "icon": "🫘",
        "color": "#0ea5e9",
        "description": "Screen for chronic kidney disease from renal function markers.",
        "features": [
            {"name": "Age of the patient", "label": "Age of Patient", "type": "number", "min": 1, "max": 120, "default": 50},
            {"name": "Blood pressure (mm/Hg)", "label": "Blood Pressure (mm Hg)", "type": "number", "min": 50, "max": 200, "default": 80},
            {"name": "Specific gravity of urine", "label": "Specific Gravity", "type": "float", "min": 1.000, "max": 1.030, "default": 1.020},
            {"name": "Albumin in urine", "label": "Albumin Level (0-5)", "type": "select", "options": [0, 1, 2, 3, 4, 5]},
            {"name": "Random blood glucose level (mg/dl)", "label": "Random Blood Glucose (mg/dl)", "type": "number", "min": 50, "max": 500, "default": 120},
            {"name": "Blood urea (mg/dl)", "label": "Blood Urea (mg/dl)", "type": "number", "min": 10, "max": 300, "default": 40}
        ]
    },
    "Liver Disease": {
        "model_path": "models/liver_model.pkl",
        "dataset_path": "datasets/liver.csv",
        "target_col": "is_patient",
        "positive_class": 1,
        "icon": "🧪",
        "color": "#22c55e",
        "description": "Evaluate liver function panels for signs of hepatic disease.",
        "features": [
            {"name": "age", "label": "Age (Years)", "type": "number", "min": 1, "max": 100, "default": 45},
            {"name": "tot_bilirubin", "label": "Total Bilirubin (mg/dL)", "type": "float", "min": 0.1, "max": 30.0, "default": 1.0},
            {"name": "direct_bilirubin", "label": "Direct Bilirubin (mg/dL)", "type": "float", "min": 0.1, "max": 15.0, "default": 0.3},
            {"name": "alkphos", "label": "Alkaline Phosphatase (IU/L)", "type": "number", "min": 50, "max": 2000, "default": 200}
        ]
    },
    "Stroke Risk": {
        "model_path": "models/stroke_model.pkl",
        "dataset_path": "datasets/stroke.csv",
        "target_col": "stroke",
        "positive_class": 1,
        "icon": "🩺",
        "color": "#ec4899",
        "description": "Predict stroke risk from vascular and metabolic history.",
        "features": [
            {"name": "age", "label": "Age (Years)", "type": "number", "min": 1, "max": 120, "default": 55},
            {"name": "hypertension", "label": "Hypertension History (0: No, 1: Yes)", "type": "select", "options": [0, 1]},
            {"name": "heart_disease", "label": "Heart Disease History (0: No, 1: Yes)", "type": "select", "options": [0, 1]},
            {"name": "avg_glucose_level", "label": "Average Glucose Level (mg/dL)", "type": "float", "min": 50.0, "max": 300.0, "default": 105.0},
            {"name": "bmi", "label": "BMI (kg/m²)", "type": "float", "min": 10.0, "max": 60.0, "default": 27.5}
        ]
    },
    "Breast Cancer": {
        "model_path": "models/breast_cancer_model.pkl",
        "dataset_path": "datasets/breast_cancer.csv",
        "target_col": "diagnosis",
        "positive_class": "M",
        "icon": "🔬",
        "color": "#d946ef",
        "description": "Classify tumor characteristics as benign or malignant.",
        "features": [
            {"name": "radius_mean", "label": "Mean Radius (mm)", "type": "float", "min": 5.0, "max": 35.0, "default": 14.1},
            {"name": "texture_mean", "label": "Mean Texture", "type": "float", "min": 9.0, "max": 40.0, "default": 19.2},
            {"name": "perimeter_mean", "label": "Mean Perimeter (mm)", "type": "float", "min": 40.0, "max": 190.0, "default": 91.9},
            {"name": "area_mean", "label": "Mean Area (mm²)", "type": "float", "min": 140.0, "max": 2500.0, "default": 654.0},
            {"name": "smoothness_mean", "label": "Mean Smoothness", "type": "float", "min": 0.05, "max": 0.25, "default": 0.096}
        ]
    },
    "Hypertension": {
        "model_path": "models/hypertension_model.pkl",
        "dataset_path": "datasets/hypertension.csv",
        "target_col": "Hypertension",
        "positive_class": "High",
        "icon": "📈",
        "color": "#14b8a6",
        "description": "Gauge hypertension risk from blood pressure and BMI trends.",
        "features": [
            {"name": "Age", "label": "Age (Years)", "type": "number", "min": 1, "max": 100, "default": 40},
            {"name": "Systolic_BP", "label": "Systolic BP (mm Hg)", "type": "number", "min": 80, "max": 220, "default": 120},
            {"name": "Diastolic_BP", "label": "Diastolic BP (mm Hg)", "type": "number", "min": 50, "max": 140, "default": 80},
            {"name": "BMI", "label": "BMI (kg/m²)", "type": "float", "min": 10.0, "max": 60.0, "default": 24.5},
            {"name": "Cholesterol", "label": "Cholesterol Level (mg/dL)", "type": "number", "min": 100, "max": 400, "default": 190}
        ]
    }
}