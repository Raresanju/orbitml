# ml/train_baselines.py
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from models.ml.utils import load_data, regression_metrics

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

def flatten_sequences(X):
    # (N, T, F) -> (N, T*F)
    return X.reshape(X.shape[0], -1)

def main():
    print("[*] Loading data...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    X_train_f = flatten_sequences(X_train)
    X_val_f = flatten_sequences(X_val)
    X_test_f = flatten_sequences(X_test)

    # ------------------------
    # Random Forest
    # ------------------------
    print("[*] Training RandomForestRegressor...")
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_train_f, y_train)

    print("[*] Evaluating RandomForest...")
    y_val_pred = rf.predict(X_val_f)
    regression_metrics(y_val, y_val_pred, name="RandomForest (val)")

    y_test_pred = rf.predict(X_test_f)
    regression_metrics(y_test, y_test_pred, name="RandomForest (test)")

    joblib.dump(rf, MODELS_DIR / "rf_severity.pkl")
    print("[+] Saved models/rf_severity.pkl")

    # ------------------------
    # Gradient Boosting
    # ------------------------
    print("[*] Training GradientBoostingRegressor...")
    gbr = GradientBoostingRegressor(random_state=42)
    gbr.fit(X_train_f, y_train)

    print("[*] Evaluating GradientBoosting...")
    y_val_pred = gbr.predict(X_val_f)
    regression_metrics(y_val, y_val_pred, name="GradientBoosting (val)")

    y_test_pred = gbr.predict(X_test_f)
    regression_metrics(y_test, y_test_pred, name="GradientBoosting (test)")

    joblib.dump(gbr, MODELS_DIR / "gbr_severity.pkl")
    print("[+] Saved models/gbr_severity.pkl")

if __name__ == "__main__":
    main()
    