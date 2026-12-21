# Orbital Debris Risk AI - Full Stack

Complete ML pipeline for orbital debris risk prediction with:
- **Backend**: FastAPI (inference API)
- **Frontend**: React + Three.js (interactive visualization)
- **ML Models**: Ensemble of LSTM, Transformer, Random Forest, Gradient Boosting
- **Legacy**: Streamlit app (optional)

## Quick Start

### Backend
```bash
cd backend
pip install -r requirements.txt
python main.py
# API available at http://localhost:8000
```

### Frontend
```bash
cd frontend
npm install
npm start
# Frontend available at http://localhost:3000 (or 5173 with Vite)
```

## Project Structure

```
orbital_ml/
├── backend/                    # FastAPI server
│   ├── main.py                # FastAPI app
│   ├── inference.py           # Model loading & inference
│   ├── requirements.txt
│   └── README.md
│
├── frontend/                   # React + Three.js UI
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   ├── services/
│   │   └── styles/
│   ├── package.json
│   └── README.md
│
├── pipeline/                   # Data preprocessing (reused)
│   ├── fetch.py              # Fetch GP data
│   ├── parse.py              # Parse TLE
│   ├── propagate.py          # Propagate orbits (SGP4)
│   ├── features.py           # Feature extraction
│   ├── labels.py             # Label generation
│   └── __init__.py
│
├── models/                     # Pre-trained models (reused)
│   ├── lstm_severity.pt
│   ├── transformer_severity.pt
│   ├── predictions_*.npy
│   └── ...
│
├── datasets/                   # Training data (reused)
│   ├── orbit_timeseries.csv
│   ├── X_sequences.npy
│   └── y_targets.npy
│
├── app.py                      # Legacy Streamlit UI (optional)
├── requirements.txt            # Root dependencies (legacy)
├── docker-compose.yml          # Local dev with Docker
├── README.md                   # This file
└── ...
```

## Architecture

```
┌─────────────────┐
│   Frontend      │
│  React + Three  │ ◄─── http://localhost:3000
│     .js         │
└────────┬────────┘
         │ HTTP Requests
         │ (Axios)
         ▼
┌─────────────────┐
│   FastAPI       │
│   Backend       │ ◄─── http://localhost:8000
│                 │
│  /predict       │
│  /health        │
│  /info          │
└────────┬────────┘
         │ Import
         │
         ├─► pipeline/     (Data prep)
         ├─► models/       (Pre-trained)
         └─► inference.py  (Predictions)
```

## Development with Docker

```bash
docker-compose up -d
# Backend: http://localhost:8000
# Frontend: http://localhost:3000
```

See `docker-compose.yml` for configuration.

## API Documentation

When backend is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Models

| Model | Type | Location |
|-------|------|----------|
| LSTM | Sequence | `models/lstm_severity.pt` |
| Transformer | Attention-based | `models/transformer_severity.pt` |
| Random Forest | Ensemble | `models/predictions_rf.npy` |
| Gradient Boosting | Tree-based | `models/predictions_gbr.npy` |

Ensemble predictions **average** all models.

## Features

- ✅ Real-time debris tracking
- ✅ ML-based risk scoring
- ✅ Interactive 3D visualization
- ✅ REST API for integrations
- ✅ Ensemble predictions
- ✅ Risk classification (low/medium/high)

## Next Steps

1. **Frontend Setup**: `cd frontend && npm install && npm start`
2. **Backend Setup**: `cd backend && pip install -r requirements.txt && python main.py`
3. **View API Docs**: http://localhost:8000/docs
4. **Build UI Components**: Implement `OrbitalVisualization.tsx`
5. **Deploy**: Use Docker or cloud platforms (AWS/GCP/Azure)

## References

- [FastAPI Docs](https://fastapi.tiangolo.com/)
- [React Three Fiber](https://docs.pmnd.rs/react-three-fiber/)
- [SGP4 Propagation](https://pypi.org/project/sgp4/)

## License

Your choice of license here
