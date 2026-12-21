# ml/predict.py
import numpy as np
import joblib
from pathlib import Path
import torch
import torch.nn as nn

from models.ml.utils import load_data

MODELS_DIR = Path("models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load baseline models
def load_baseline_models():
    rf = joblib.load(MODELS_DIR / "rf_severity.pkl")
    gbr = joblib.load(MODELS_DIR / "gbr_severity.pkl")
    return rf, gbr


# Load deep learning models
def load_lstm_model(input_dim):
    from models.ml.train_lstm import LSTMRegressor
    model = LSTMRegressor(input_dim=input_dim, hidden_dim=64, num_layers=2, dropout=0.2)
    model.load_state_dict(torch.load(MODELS_DIR / "lstm_severity.pt", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def load_transformer_model(input_dim):
    from models.ml.train_transformer import TransformerRegressor
    model = TransformerRegressor(input_dim=input_dim, d_model=64, nhead=4, num_layers=3)
    model.load_state_dict(torch.load(MODELS_DIR / "transformer_severity.pt", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


# Prediction functions
def predict_baselines(X_test):
    """Predict using Random Forest and Gradient Boosting"""
    rf, gbr = load_baseline_models()
    
    # Flatten sequences for baseline models
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    rf_preds = rf.predict(X_test_flat)
    gbr_preds = gbr.predict(X_test_flat)
    
    return {
        "random_forest": rf_preds,
        "gradient_boosting": gbr_preds
    }


def predict_lstm(X_test):
    """Predict using LSTM"""
    input_dim = X_test.shape[2]
    model = load_lstm_model(input_dim)
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        preds = model(X_test_t)
    
    return preds.cpu().numpy()


def predict_transformer(X_test):
    """Predict using Transformer"""
    input_dim = X_test.shape[2]
    model = load_transformer_model(input_dim)
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        preds = model(X_test_t)
    
    return preds.cpu().numpy()


def main():
    print("[*] Loading test data...")
    _, _, X_test, _, _, y_test = load_data()
    
    print(f"[*] Test set size: {X_test.shape}")
    
    # Baseline predictions
    print("\n[*] Making baseline predictions...")
    baseline_preds = predict_baselines(X_test)
    print(f"    Random Forest predictions (first 5): {baseline_preds['random_forest'][:5]}")
    print(f"    Gradient Boosting predictions (first 5): {baseline_preds['gradient_boosting'][:5]}")
    
    # LSTM predictions
    print("\n[*] Making LSTM predictions...")
    lstm_preds = predict_lstm(X_test)
    print(f"    LSTM predictions (first 5): {lstm_preds[:5]}")
    
    # Transformer predictions
    print("\n[*] Making Transformer predictions...")
    transformer_preds = predict_transformer(X_test)
    print(f"    Transformer predictions (first 5): {transformer_preds[:5]}")
    
    # Compare with ground truth
    print(f"\n[*] Ground truth (first 5): {y_test[:5]}")
    
    # Ensemble: average all predictions
    print("\n[*] Ensemble prediction (average of all 4 models)...")
    ensemble_pred = (
        baseline_preds['random_forest'] + 
        baseline_preds['gradient_boosting'] + 
        lstm_preds + 
        transformer_preds
    ) / 4
    print(f"    Ensemble predictions (first 5): {ensemble_pred[:5]}")
    
    # Save predictions
    np.save(MODELS_DIR / "predictions_rf.npy", baseline_preds['random_forest'])
    np.save(MODELS_DIR / "predictions_gbr.npy", baseline_preds['gradient_boosting'])
    np.save(MODELS_DIR / "predictions_lstm.npy", lstm_preds)
    np.save(MODELS_DIR / "predictions_transformer.npy", transformer_preds)
    np.save(MODELS_DIR / "predictions_ensemble.npy", ensemble_pred)
    
    print("\n[+] Predictions saved to models/predictions_*.npy")


if __name__ == "__main__":
    main()
