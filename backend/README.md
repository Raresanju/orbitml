# Backend: FastAPI Orbital Debris Risk API

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Run

```bash
# Development server (with auto-reload)
python main.py

# Or with uvicorn directly
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Endpoints

### Health Check
```
GET /health
```
Returns status and loaded models.

### Get Info
```
GET /info
```
Returns feature columns and available models.

### Predict
```
POST /predict
```
Request body:
```json
{
  "satellites": [
    {
      "sat_name": "ISS",
      "speed": 7.66,
      "altitude": 408,
      "nearest_dist": 0.5,
      "local_density": 0.02,
      "rel_speed": 2.1,
      "t_ca": 3.2,
      "d_ca": 0.15
    }
  ]
}
```

Response:
```json
{
  "ensemble": [0.45],
  "individual": {
    "rf": [0.42],
    "gbr": [0.48]
  },
  "risk_level": ["medium"]
}
```

## Project Structure

```
backend/
├── main.py           # FastAPI app
├── inference.py      # Model loading & inference
├── requirements.txt  # Dependencies
└── README.md         # This file
```

## Models Referenced

The backend loads pre-trained models from `../models/`:
- `lstm_severity.pt` - LSTM model
- `transformer_severity.pt` - Transformer model
- `predictions_rf.npy` - Random Forest predictions
- `predictions_gbr.npy` - Gradient Boosting predictions

And uses the pipeline from `../pipeline/` for data preprocessing.
