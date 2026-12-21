# backend/inference.py
"""Model inference module for orbital debris risk prediction."""

import torch
import numpy as np
import joblib
from pathlib import Path
from typing import List, Dict, Optional
import warnings

# Import shared model architectures
from models.model_architectures import TransformerRegressor, LSTMRegressor

# Model paths
MODELS_DIR = Path(__file__).parent / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Feature columns
FEATURE_COLS = [
    "speed", "altitude", "nearest_dist", "local_density",
    "rel_speed", "t_ca", "d_ca"
]


class OrbitalDebrisPredictor:
    """
    Ensemble model for orbital debris risk prediction.
    
    Loads and manages multiple ML models (Transformer, LSTM, Random Forest, Gradient Boosting)
    and provides ensemble predictions.
    """
    
    def __init__(self, models_dir: Optional[Path] = None):
        self.device = DEVICE
        self.models_dir = models_dir or MODELS_DIR
        self.models = {}
        self.available_models = []
        self._load_models()
    
    def _load_models(self):
        """Load all trained models with proper error handling."""
        # Load Transformer
        transformer_path = self.models_dir / "transformer_severity.pt"
        if transformer_path.exists():
            try:
                model = TransformerRegressor(len(FEATURE_COLS))
                state_dict = torch.load(transformer_path, map_location=self.device)
                model.load_state_dict(state_dict)
                model.to(self.device)
                model.eval()
                self.models["transformer"] = model
                self.available_models.append("transformer")
                print(f"[+] Transformer loaded from {transformer_path}")
            except Exception as e:
                warnings.warn(f"Failed to load Transformer: {e}")
        
        # Load LSTM
        lstm_path = self.models_dir / "lstm_severity.pt"
        if lstm_path.exists():
            try:
                model = LSTMRegressor(len(FEATURE_COLS))
                state_dict = torch.load(lstm_path, map_location=self.device)
                model.load_state_dict(state_dict)
                model.to(self.device)
                model.eval()
                self.models["lstm"] = model
                self.available_models.append("lstm")
                print(f"[+] LSTM loaded from {lstm_path}")
            except Exception as e:
                warnings.warn(f"Failed to load LSTM: {e}")
        
        # Load Random Forest
        rf_path = self.models_dir / "rf_severity.pkl"
        if rf_path.exists():
            try:
                self.models["rf"] = joblib.load(rf_path)
                self.available_models.append("rf")
                print(f"[+] Random Forest loaded from {rf_path}")
            except Exception as e:
                warnings.warn(f"Failed to load Random Forest: {e}")
        
        # Load Gradient Boosting
        gbr_path = self.models_dir / "gbr_severity.pkl"
        if gbr_path.exists():
            try:
                self.models["gbr"] = joblib.load(gbr_path)
                self.available_models.append("gbr")
                print(f"[+] Gradient Boosting loaded from {gbr_path}")
            except Exception as e:
                warnings.warn(f"Failed to load Gradient Boosting: {e}")
        
        if len(self.available_models) > 1:
            self.available_models.append("ensemble")
        
        print(f"[+] Available models: {self.available_models}")
    
    def predict(
        self, 
        features: List[Dict], 
        model: str = "ensemble"
    ) -> Dict:
        """
        Predict collision risk severity for given satellite features.
        
        Args:
            features: List of dicts containing feature values
            model: Model to use ('transformer', 'lstm', 'rf', 'gbr', 'ensemble')
            
        Returns:
            Dict with predictions and metadata
        """
        model = model.lower()
        
        if model not in self.available_models:
            raise ValueError(
                f"Model '{model}' not available. "
                f"Available: {self.available_models}"
            )
        
        # Convert features to numpy array
        feature_array = np.array([
            [f.get(col, 0.0) for col in FEATURE_COLS] 
            for f in features
        ], dtype=np.float32)
        
        # Handle NaN/Inf
        feature_array = np.nan_to_num(feature_array, nan=0.0, posinf=0.0, neginf=0.0)
        
        predictions = {}
        
        # Get predictions from selected model(s)
        if model == "ensemble":
            all_preds = []
            
            if "transformer" in self.models:
                X_t = torch.tensor(feature_array, dtype=torch.float32).unsqueeze(1).to(self.device)
                with torch.no_grad():
                    all_preds.append(self.models["transformer"](X_t).cpu().numpy())
            
            if "lstm" in self.models:
                X_t = torch.tensor(feature_array, dtype=torch.float32).unsqueeze(1).to(self.device)
                with torch.no_grad():
                    all_preds.append(self.models["lstm"](X_t).cpu().numpy())
            
            if "rf" in self.models:
                all_preds.append(self.models["rf"].predict(feature_array))
            
            if "gbr" in self.models:
                all_preds.append(self.models["gbr"].predict(feature_array))
            
            if not all_preds:
                raise RuntimeError("No models available for ensemble prediction")
            
            preds = np.mean(all_preds, axis=0)
            predictions["model_used"] = "ensemble"
            predictions["models_in_ensemble"] = [
                m for m in self.available_models if m != "ensemble"
            ]
            
        elif model == "transformer" and "transformer" in self.models:
            X_t = torch.tensor(feature_array, dtype=torch.float32).unsqueeze(1).to(self.device)
            with torch.no_grad():
                preds = self.models["transformer"](X_t).cpu().numpy()
            predictions["model_used"] = "transformer"
            
        elif model == "lstm" and "lstm" in self.models:
            X_t = torch.tensor(feature_array, dtype=torch.float32).unsqueeze(1).to(self.device)
            with torch.no_grad():
                preds = self.models["lstm"](X_t).cpu().numpy()
            predictions["model_used"] = "lstm"
            
        elif model == "rf" and "rf" in self.models:
            preds = self.models["rf"].predict(feature_array)
            predictions["model_used"] = "rf"
            
        elif model == "gbr" and "gbr" in self.models:
            preds = self.models["gbr"].predict(feature_array)
            predictions["model_used"] = "gbr"
            
        else:
            raise RuntimeError(f"Model '{model}' not loaded properly")
        
        predictions["severity_scores"] = preds.tolist()
        predictions["high_risk_threshold"] = float(np.percentile(preds, 90)) if len(preds) > 1 else 10.0
        predictions["high_risk_flags"] = [
            s > predictions["high_risk_threshold"] for s in preds
        ]
        predictions["count"] = len(preds)
        
        return predictions
    
    def get_available_models(self) -> List[str]:
        """Return list of available model names."""
        return self.available_models.copy()


# Global predictor instance
predictor = OrbitalDebrisPredictor()


def quick_predict(features: List[Dict], model: str = "ensemble") -> List[float]:
    """
    Quick prediction function that returns just severity scores.
    
    Args:
        features: List of feature dicts
        model: Model to use
        
    Returns:
        List of severity scores
    """
    result = predictor.predict(features, model=model)
    return result["severity_scores"]
