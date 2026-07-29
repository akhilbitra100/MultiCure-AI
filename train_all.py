"""
train_all.py — Trains and exports a model artifact for every disease module
defined in config.py.

Fixes applied vs. the original version:
  1. Categorical (object-dtype) feature encoders are now PERSISTED and saved
     alongside the model, instead of being fit and thrown away. app.py can
     now correctly encode categorical input at inference time.
  2. Diabetes' derived "Outcome" target is only built when the required
     source column is actually present; otherwise a clear, actionable error
     is raised instead of a bare KeyError deep in pandas.
  3. Feature columns are validated against the dataset up front, so a typo'd
     or drifted column name in config.py produces one clear message instead
     of a cryptic KeyError mid-pipeline.
  4. The "positive" class probability index is resolved from the target's
     actual encoding (via config["positive_class"]) instead of being
     hardcoded to 1, which broke silently for non-numeric / inverted labels.
     Also supports positive_class being a LIST of labels for multi-class
     risk staging (e.g. CKD), summing those class probabilities.
  5. Test-set accuracy is computed and stored in the artifact so the UI can
     show users how reliable each module is.

Each exported .pkl is now a dict (an "artifact"), not a bare pipeline:
    {
        "pipeline": sklearn Pipeline (StandardScaler + RandomForestClassifier),
        "feature_names": [...],                # exact column order expected
        "feature_encoders": {col: LabelEncoder},# only for object-dtype features
        "target_encoder": LabelEncoder | None,  # None if target was already numeric
        "positive_index": int | list[int],      # correct column(s) in predict_proba()
        "accuracy": float,                      # held-out test accuracy
        "trained_rows": int
    }
"""

import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

from config import DISEASE_CONFIG

os.makedirs("models", exist_ok=True)


def _resolve_positive_index(y_raw, y_encoded, target_encoder, positive_class):
    """
    Figure out which column(s) of predict_proba() correspond to "at risk".

    Previously this was hardcoded as index 1, which only happens to be
    correct when the target is numeric 0/1 with 1 already meaning positive.
    This resolves it properly for any label type, and also supports
    positive_class being a LIST of labels (for multi-class risk staging,
    e.g. CKD's High/Moderate/Low/Severe vs. No_Disease) — in that case the
    returned value is a list of indices whose probabilities get summed at
    inference time instead of a single index.
    """
    is_multi = isinstance(positive_class, (list, tuple, set))
    wanted = list(positive_class) if is_multi else [positive_class]

    if target_encoder is not None:
        classes = list(target_encoder.classes_)
        str_classes = [str(c) for c in classes]
        found = [str_classes.index(str(w)) for w in wanted if str(w) in str_classes]
        missing = [w for w in wanted if str(w) not in str_classes]
        if missing:
            print(f"   ⚠️ positive_class {missing} not found in {classes}; "
                  f"{'defaulting to last class' if not found else 'using only the matches found'}.")
        if not found:
            found = [len(classes) - 1]
        return found if is_multi else found[0]
    else:
        unique_vals = sorted(pd.unique(y_encoded))
        found = [unique_vals.index(w) for w in wanted if w in unique_vals]
        missing = [w for w in wanted if w not in unique_vals]
        if missing:
            print(f"   ⚠️ positive_class {missing} not found in {unique_vals}; "
                  f"{'defaulting to index 1' if not found else 'using only the matches found'}.")
        if not found:
            found = [1] if len(unique_vals) > 1 else [0]
        return found if is_multi else found[0]


def train_and_export():
    results = []

    for disease_name, info in DISEASE_CONFIG.items():
        print(f"\n=== {disease_name} ===")

        if not os.path.exists(info["dataset_path"]):
            print(f"⚠️ Skipping: dataset missing at {info['dataset_path']}")
            results.append((disease_name, "skipped-no-dataset"))
            continue

        try:
            df = pd.read_csv(info["dataset_path"])

            # --- Fix #2: guarded derived-target construction (e.g. Diabetes) ---
            derived = info.get("requires_derived_target")
            if derived:
                source_col = derived["source_col"]
                if info["target_col"] not in df.columns:
                    if source_col not in df.columns:
                        raise ValueError(
                            f"Target column '{info['target_col']}' is missing, and the "
                            f"derived-target source column '{source_col}' is also missing "
                            f"from {info['dataset_path']}. Cannot construct a target."
                        )
                    df[info["target_col"]] = (df[source_col] >= derived["threshold"]).astype(int)

            # --- Fix #3: validate all configured feature columns exist ---
            feature_names = [feat["name"] for feat in info["features"]]
            missing_cols = [c for c in feature_names if c not in df.columns]
            if missing_cols:
                raise ValueError(
                    f"Configured feature(s) not found in {info['dataset_path']}: "
                    f"{missing_cols}. Check for typos/casing drift between config.py "
                    f"and the CSV header."
                )
            if info["target_col"] not in df.columns:
                raise ValueError(
                    f"Target column '{info['target_col']}' not found in "
                    f"{info['dataset_path']}. Available columns: {list(df.columns)}"
                )

            X = df[feature_names].copy()
            y_raw = df[info["target_col"]].copy()

            # --- Fix #1: persist categorical encoders instead of discarding them ---
            # Note: checking `dtype == "object"` is not reliable across pandas
            # versions — pandas 2.x/3.x can infer text columns as a dedicated
            # `string` dtype instead of `object`. Using is_numeric_dtype (and
            # treating everything non-numeric as categorical) is robust to both.
            feature_encoders = {}
            for col in X.columns:
                if not pd.api.types.is_numeric_dtype(X[col]):
                    enc = LabelEncoder()
                    X[col] = enc.fit_transform(X[col].astype(str))
                    feature_encoders[col] = enc
                else:
                    X[col] = X[col].fillna(X[col].median())

            target_encoder = None
            if not pd.api.types.is_numeric_dtype(y_raw):
                target_encoder = LabelEncoder()
                y = target_encoder.fit_transform(y_raw.astype(str))
            else:
                y = y_raw.fillna(y_raw.mode()[0])

            positive_index = _resolve_positive_index(
                y_raw, y, target_encoder, info.get("positive_class", 1)
            )

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42,
                stratify=y if pd.Series(y).nunique() > 1 else None
            )

            pipeline = make_pipeline(
                StandardScaler(),
                RandomForestClassifier(n_estimators=100, random_state=42)
            )
            pipeline.fit(X_train, y_train)

            acc = accuracy_score(y_test, pipeline.predict(X_test))

            artifact = {
                "pipeline": pipeline,
                "feature_names": feature_names,
                "feature_encoders": feature_encoders,
                "target_encoder": target_encoder,
                "positive_index": positive_index,
                "accuracy": float(acc),
                "trained_rows": int(len(df)),
            }
            joblib.dump(artifact, info["model_path"])

            print(f"✅ Trained & exported ({len(df)} rows, test accuracy {acc:.1%}, "
                  f"positive_index={positive_index})")
            results.append((disease_name, f"ok-{acc:.1%}"))

        except Exception as e:
            print(f"❌ Error training {disease_name}: {e}")
            results.append((disease_name, f"error: {e}"))

    print("\n=== Summary ===")
    for name, status in results:
        print(f"  {name:<25} {status}")


if __name__ == "__main__":
    train_and_export()