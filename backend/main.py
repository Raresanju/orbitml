from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime, timedelta
import numpy as np
import torch
import joblib
from pathlib import Path
import pandas as pd
import time
import requests
import os

from pipeline.fetch import fetch_gp_json_safe
from pipeline.parse import parse_gp_json_to_tles, parse_iss_from_gp_json
from pipeline.propagate import propagate_sats
from pipeline.features import compute_features
from pipeline.labels import add_labels
from models.model_architectures import TransformerRegressor, LSTMRegressor

app = FastAPI(
    title="Orbit ML Backend",
    description="ML-powered orbital debris collision risk prediction API",
    version="1.0.0"
)

# CORS - Allow frontend origin, configurable via env
frontend_origin = os.getenv("CORS_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin, "http://localhost:5173"],  # Common dev ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURE_COLS = [
    "speed", "altitude", "nearest_dist", "local_density",
    "rel_speed", "t_ca", "d_ca"
]

# ===============================
# PYDANTIC MODELS
# ===============================

class SatelliteInput(BaseModel):
    sat_name: str = Field(..., description="Satellite name")
    speed: float = Field(..., description="Orbital speed (km/s)")
    altitude: float = Field(..., description="Altitude above Earth surface (km)")
    nearest_dist: float = Field(..., description="Distance to nearest neighbor (km)")
    local_density: float = Field(..., description="Local object density (objects/km³)")
    rel_speed: float = Field(..., description="Relative speed to nearest neighbor (km/s)")
    t_ca: float = Field(..., description="Time to closest approach (seconds)")
    d_ca: float = Field(..., description="Distance at closest approach (km)")

class PredictRequest(BaseModel):
    satellites: List[SatelliteInput] = Field(..., description="List of satellite data for prediction")
    model: str = Field(default="ensemble", description="Model to use: transformer, lstm, rf, gbr, ensemble")

class PredictionResult(BaseModel):
    sat_name: str
    predicted_severity: float
    is_high_risk: bool
    model_used: str

class PredictResponse(BaseModel):
    predictions: List[PredictionResult]
    model_used: str
    timestamp: str
    count: int

class OrbitParams(BaseModel):
    hours: int = Field(default=24, ge=1, le=168, description="Propagation hours")
    step_minutes: int = Field(default=30, ge=5, le=120, description="Time step in minutes")

# ===============================
# GLOBAL CACHE (VERY IMPORTANT)
# ===============================

TLE_CACHE = None
NAME_CACHE = None
LAST_FETCH_TIME = 0
CACHE_DURATION = 24 * 60 * 60  # 24 hours - extend cache to avoid rate limiting
LAST_ISS_FETCH = 0
ISS_CACHE = None
ISS_CACHE_DURATION = 12 * 60 * 60  # 12 hours for ISS

def _fetch_iss_data():
    """
    Fetch ISS data from CelesTrak stations group.
    Uses dedicated ISS parser to identify ISS among other space stations.
    """
    global LAST_ISS_FETCH, ISS_CACHE
    
    now = time.time()
    
    # Return cached data if fresh
    if ISS_CACHE is not None and (now - LAST_ISS_FETCH) < ISS_CACHE_DURATION:
        return ISS_CACHE
    
    try:
        url = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json"
        headers = {"User-Agent": "OrbitML/1.0 (+github.com/orbit_ml)"}
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            stations_json = response.json()
            # Use dedicated ISS parser to find ISS among all stations
            iss_sats, iss_name_map = parse_iss_from_gp_json(stations_json)
            
            if iss_sats:
                ISS_CACHE = (iss_sats, iss_name_map)
                LAST_ISS_FETCH = now
                print(f"[+] ISS data fetched: {len(iss_sats)} ISS objects")
                return ISS_CACHE
            else:
                print("[!] No ISS found in stations data")
        else:
            print(f"[!] ISS fetch failed: HTTP {response.status_code}")
    except Exception as e:
        print(f"[!] ISS fetch error: {e}")
    
    # Return cached data even if stale, or None if never fetched
    return ISS_CACHE

def get_cached_satellites():
    global TLE_CACHE, NAME_CACHE, LAST_FETCH_TIME

    now = time.time()

    if TLE_CACHE is not None and (now - LAST_FETCH_TIME) < CACHE_DURATION:
        cache_age = (now - LAST_FETCH_TIME) / 3600
        print(f"[+] Using cached satellites ({cache_age:.1f}h old)")
        sats = TLE_CACHE.copy()
        name_map = NAME_CACHE.copy()
        
        # Try to add ISS if not already there
        iss_data = _fetch_iss_data()
        if iss_data:
            iss_sats, iss_name_map = iss_data
            sats.extend(iss_sats)  # sats is a list, use extend
            name_map.update(iss_name_map)
        
        return sats, name_map

    print("[*] Cache expired, fetching fresh GP data from CelesTrak...")
    time.sleep(2)  # Respect rate limiting before request

    gp_json = fetch_gp_json_safe()
    sats, name_map = parse_gp_json_to_tles(gp_json)

    TLE_CACHE = sats.copy()
    NAME_CACHE = name_map.copy()
    LAST_FETCH_TIME = now

    print(f"[+] Cached {len(sats)} satellites")
    
    # Try to add ISS
    time.sleep(2)  # Rate limiting
    iss_data = _fetch_iss_data()
    if iss_data:
        iss_sats, iss_name_map = iss_data
        sats.extend(iss_sats)  # sats is a list, use extend
        name_map.update(iss_name_map)
        print(f"[+] Added ISS, total: {len(sats)} satellites")

    return sats, name_map


# ===============================
# MODEL LOADING
# ===============================

transformer = None
lstm = None
rf = None
gbr = None

def load_models():
    global transformer, lstm, rf, gbr

    # Load Transformer
    t_path = MODELS_DIR / "transformer_severity.pt"
    if t_path.exists():
        try:
            model = TransformerRegressor(len(FEATURE_COLS))
            model.load_state_dict(torch.load(t_path, map_location=DEVICE))
            model.to(DEVICE)
            model.eval()
            transformer = model
            print("[+] Transformer loaded")
        except Exception as e:
            print(f"[!] Transformer load failed: {e}")

    # Load LSTM
    l_path = MODELS_DIR / "lstm_severity.pt"
    if l_path.exists():
        try:
            model = LSTMRegressor(len(FEATURE_COLS))
            model.load_state_dict(torch.load(l_path, map_location=DEVICE))
            model.to(DEVICE)
            model.eval()
            lstm = model
            print("[+] LSTM loaded")
        except Exception as e:
            print(f"[!] LSTM load failed: {e}")

    # Load Random Forest
    rf_path = MODELS_DIR / "rf_severity.pkl"
    if rf_path.exists():
        try:
            rf = joblib.load(rf_path)
            print("[+] RF loaded")
        except Exception as e:
            print(f"[!] RF load failed: {e}")

    # Load Gradient Boosting
    gbr_path = MODELS_DIR / "gbr_severity.pkl"
    if gbr_path.exists():
        try:
            gbr = joblib.load(gbr_path)
            print("[+] GBR loaded")
        except Exception as e:
            print(f"[!] GBR load failed: {e}")

load_models()

def get_available_models():
    """Return list of available models"""
    available = []
    if transformer is not None:
        available.append("transformer")
    if lstm is not None:
        available.append("lstm")
    if rf is not None:
        available.append("rf")
    if gbr is not None:
        available.append("gbr")
    if len(available) > 1:
        available.append("ensemble")
    return available

# ===============================
# HEALTH & INFO
# ===============================

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "models_available": get_available_models()
    }

@app.get("/api/info")
def info():
    return {
        "name": "Orbit ML Backend",
        "version": "1.0.0",
        "description": "ML-powered orbital debris collision risk prediction",
        "endpoints": {
            "health": "/api/health",
            "info": "/api/info",
            "orbits": "/api/orbits?hours=24&step_minutes=30",
            "iss": "/api/iss?hours=24&step_minutes=30 - ISS tracking",
            "predict": "/api/predict (POST)",
            "predict_get": "/api/predict (GET) - live data"
        },
        "models_available": get_available_models(),
        "features": FEATURE_COLS
    }

# ===============================
# ORBITS
# ===============================

@app.get("/api/orbits")
def get_orbits(hours: int = 24, step_minutes: int = 30):

    sats, name_map = get_cached_satellites()

    if not sats:
        return {"positions": []}

    start = datetime.utcnow()
    n_steps = int((hours * 60) / step_minutes)
    times = [start + timedelta(minutes=step_minutes * i) for i in range(n_steps)]

    prop, _ = propagate_sats(sats, times)

    rows = []
    for obj_id, recs in prop.items():
        name = name_map.get(obj_id, f"OBJ-{obj_id}")

        for r in recs:
            r["name"] = name
            rows.append(r)

    print(f"[+] Returning {len(rows)} propagated rows")

    return {"positions": rows}

# ===============================
# ISS ENDPOINT
# ===============================

@app.get("/api/iss")
def get_iss_orbit(hours: int = 24, step_minutes: int = 30):
    """
    Get orbit data specifically for the International Space Station (ISS).
    
    - **hours**: Propagation horizon (1-48 hours recommended for ISS)
    - **step_minutes**: Time step in minutes
    
    Returns ISS position history and any collision risk predictions.
    """
    if hours < 1 or hours > 48:
        raise HTTPException(status_code=400, detail="hours must be between 1 and 48 for ISS")
    
    try:
        iss_data = _fetch_iss_data()
        if not iss_data:
            return {
                "error": "ISS data not available",
                "positions": [],
                "risk_assessment": None
            }
        
        iss_sats, iss_name_map = iss_data
        
        if not iss_sats:
            return {
                "error": "No ISS TLE data found",
                "positions": [],
                "risk_assessment": None
            }
        
        start = datetime.utcnow()
        n_steps = int((hours * 60) / step_minutes)
        times = [start + timedelta(minutes=step_minutes * i) for i in range(n_steps)]
        
        prop, _ = propagate_sats(iss_sats, times)
        
        rows = []
        for obj_id, recs in prop.items():
            name = iss_name_map.get(obj_id, "ISS")
            for r in recs:
                r["name"] = name
                r["is_iss"] = True
                rows.append(r)
        
        # Get risk predictions for ISS
        if rows and transformer:
            # Build features for ISS
            import pandas as pd
            from pipeline.features import compute_features
            from pipeline.labels import add_labels
            
            raw_df = pd.DataFrame(rows)
            feat_df = compute_features(raw_df, neighbor_radius_km=50.0)
            feat_df = add_labels(feat_df, miss_dist_km=5.0, horizon_sec=6*3600)
            feat_df[FEATURE_COLS] = feat_df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            
            X = feat_df[FEATURE_COLS].values
            X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
            
            with torch.no_grad():
                preds = transformer(X_t).cpu().numpy()
            
            max_risk = float(np.max(preds))
            avg_risk = float(np.mean(preds))
            is_high_risk = max_risk > np.percentile(preds, 90) if len(preds) > 1 else max_risk > 10
            
            risk_assessment = {
                "max_severity": max_risk,
                "avg_severity": avg_risk,
                "is_high_risk": bool(is_high_risk),
                "model_used": "transformer"
            }
        else:
            risk_assessment = None
        
        print(f"[+] ISS orbit: {len(rows)} positions, risk={risk_assessment}")
        
        return {
            "iss_name": iss_name_map.get(0, "ISS"),
            "norad_id": 25544,
            "positions": rows,
            "risk_assessment": risk_assessment,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ISS data error: {str(e)}")

# ===============================
# PREDICT (POST - Primary)
# ===============================

@app.post("/api/predict", response_model=PredictResponse)
def predict_post(request: PredictRequest):
    """
    Predict collision risk for provided satellite data.
    
    Supports models: transformer, lstm, rf, gbr, ensemble (default)
    """
    if not request.satellites:
        raise HTTPException(status_code=400, detail="No satellites provided")
    
    # Validate model choice
    available_models = get_available_models()
    model_choice = request.model.lower()
    
    if model_choice not in available_models and model_choice != "ensemble":
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{model_choice}' not available. Available: {available_models}"
        )
    
    if model_choice == "ensemble" and len(available_models) < 2:
        raise HTTPException(status_code=400, detail="Ensemble requires multiple models")
    
    try:
        # Convert to DataFrame
        data = []
        for sat in request.satellites:
            data.append({
                "sat_name": sat.sat_name,
                "speed": sat.speed,
                "altitude": sat.altitude,
                "nearest_dist": sat.nearest_dist,
                "local_density": sat.local_density,
                "rel_speed": sat.rel_speed,
                "t_ca": sat.t_ca,
                "d_ca": sat.d_ca
            })
        
        df = pd.DataFrame(data)
        
        # Clean data
        df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X = df[FEATURE_COLS].values
        
        # Get predictions
        predictions = []
        model_used = model_choice
        
        if model_choice == "transformer" and transformer:
            X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
            with torch.no_grad():
                preds = transformer(X_t).cpu().numpy()
        elif model_choice == "lstm" and lstm:
            X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
            with torch.no_grad():
                preds = lstm(X_t).cpu().numpy()
        elif model_choice == "rf" and rf:
            preds = rf.predict(X)
        elif model_choice == "gbr" and gbr:
            preds = gbr.predict(X)
        elif model_choice == "ensemble":
            # Average all available models
            all_preds = []
            if transformer:
                X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                with torch.no_grad():
                    all_preds.append(transformer(X_t).cpu().numpy())
            if lstm:
                X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                with torch.no_grad():
                    all_preds.append(lstm(X_t).cpu().numpy())
            if rf:
                all_preds.append(rf.predict(X))
            if gbr:
                all_preds.append(gbr.predict(X))
            
            if not all_preds:
                raise HTTPException(status_code=500, detail="No models available for ensemble")
            
            preds = np.mean(all_preds, axis=0)
            model_used = f"ensemble({', '.join([m for m in available_models if m != 'ensemble'])})"
        else:
            raise HTTPException(status_code=400, detail=f"Model '{model_choice}' not loaded")
        
        # Build results
        results = []
        for i, sat in enumerate(request.satellites):
            severity = float(preds[i])
            is_high_risk = severity > np.percentile(preds, 90) if len(preds) > 1 else severity > 10
            
            results.append(PredictionResult(
                sat_name=sat.sat_name,
                predicted_severity=severity,
                is_high_risk=is_high_risk,
                model_used=model_used
            ))
        
        return PredictResponse(
            predictions=results,
            model_used=model_used,
            timestamp=datetime.utcnow().isoformat(),
            count=len(results)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# ===============================
# PREDICT (GET - Live Data)
# ===============================

@app.get("/api/predict")
def predict_get(
    model: str = "transformer", 
    hours: int = 24, 
    step_minutes: int = 30,
    top_k: int = 50
):
    """
    Predict collision risk using live satellite data from CelesTrak.
    
    - **model**: Model to use (transformer, lstm, rf, gbr, ensemble)
    - **hours**: Propagation horizon (1-168 hours)
    - **step_minutes**: Time step (5-120 minutes)
    - **top_k**: Return top K highest risk objects
    """
    # Validate parameters
    if hours < 1 or hours > 168:
        raise HTTPException(status_code=400, detail="hours must be between 1 and 168")
    if step_minutes < 5 or step_minutes > 120:
        raise HTTPException(status_code=400, detail="step_minutes must be between 5 and 120")
    
    available_models = get_available_models()
    if model not in available_models:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' not available. Available: {available_models}"
        )
    
    try:
        sats, name_map = get_cached_satellites()

        if not sats:
            return {"results": [], "message": "No satellite data available"}

        start = datetime.utcnow()
        n_steps = int((hours * 60) / step_minutes)
        times = [start + timedelta(minutes=step_minutes * i) for i in range(n_steps)]

        prop, _ = propagate_sats(sats, times)

        rows = []
        for obj_id, recs in prop.items():
            name = name_map.get(obj_id, f"OBJ-{obj_id}")
            for r in recs:
                r["name"] = name
                rows.append(r)

        raw_df = pd.DataFrame(rows)
        if raw_df.empty:
            return {"results": [], "message": "No propagation data produced"}

        feat_df = compute_features(raw_df)
        feat_df = add_labels(feat_df)

        feat_df[FEATURE_COLS] = (
            feat_df[FEATURE_COLS]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

        X = feat_df[FEATURE_COLS].values

        # Get predictions based on model choice
        if model == "transformer" and transformer:
            X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
            with torch.no_grad():
                preds = transformer(X_t).cpu().numpy()
        elif model == "lstm" and lstm:
            X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
            with torch.no_grad():
                preds = lstm(X_t).cpu().numpy()
        elif model == "rf" and rf:
            try:
                preds = rf.predict(X)
            except Exception as e:
                print(f"[!] RF predict failed ({e}), falling back to transformer")
                if transformer:
                    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                    with torch.no_grad():
                        preds = transformer(X_t).cpu().numpy()
                else:
                    preds = np.zeros(len(X))
        elif model == "gbr" and gbr:
            try:
                preds = gbr.predict(X)
            except Exception as e:
                print(f"[!] GBR predict failed ({e}), falling back to transformer")
                if transformer:
                    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                    with torch.no_grad():
                        preds = transformer(X_t).cpu().numpy()
                else:
                    preds = np.zeros(len(X))
        elif model == "ensemble":
            all_preds = []
            if transformer:
                X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                with torch.no_grad():
                    all_preds.append(transformer(X_t).cpu().numpy())
            if lstm:
                X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                with torch.no_grad():
                    all_preds.append(lstm(X_t).cpu().numpy())
            if rf:
                try:
                    all_preds.append(rf.predict(X))
                except Exception as e:
                    print(f"[!] RF skipped in ensemble: {e}")
            if gbr:
                try:
                    all_preds.append(gbr.predict(X))
                except Exception as e:
                    print(f"[!] GBR skipped in ensemble: {e}")
            preds = np.mean(all_preds, axis=0) if all_preds else np.zeros(len(X))
        else:
            raise HTTPException(status_code=400, detail=f"Model '{model}' not loaded")

        preds_flat = np.array(preds).flatten()
        feat_df["predicted_severity"] = preds_flat[:len(feat_df)]
        high_thresh = float(np.percentile(preds_flat, 90)) if len(preds_flat) > 1 else 0.5
        feat_df["is_high_risk"] = feat_df["predicted_severity"] > high_thresh

        # Normalize name column
        if "name" not in feat_df.columns and "sat_name" in feat_df.columns:
            feat_df["name"] = feat_df["sat_name"]
        elif "name" not in feat_df.columns:
            feat_df["name"] = feat_df.get("object_id", "UNKNOWN").astype(str)

        # Sort by severity and return top_k
        results_df = feat_df.sort_values("predicted_severity", ascending=False).head(top_k)

        return {
            "results": results_df[
                ["object_id", "name", "time", "predicted_severity", "is_high_risk"]
            ].to_dict(orient="records"),
            "model_used": model,
            "timestamp": datetime.utcnow().isoformat(),
            "total_analyzed": len(feat_df),
            "returned": len(results_df)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")