# Quick Start Guide

## 5-Minute Setup

### Backend (First Terminal)

```bash
cd backend
python -m venv venv

# Activate venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
python main.py
```

✅ Backend running at: http://localhost:8000

**Test it:**
- Health: http://localhost:8000/health
- API Docs: http://localhost:8000/docs
- Info: http://localhost:8000/info

### Frontend (Second Terminal)

```bash
cd frontend
npm install
npm start
```

✅ Frontend running at: http://localhost:3000

## API Endpoints

### Health Check
```bash
curl http://localhost:8000/health
```

### Get Info
```bash
curl http://localhost:8000/info
```

### Predict Risk
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

## What's Where

```
📁 your_project/
├── 🖥️  backend/           ← FastAPI Server (port 8000)
│   ├── main.py           ← API endpoints
│   ├── inference.py      ← Model inference logic
│   └── requirements.txt
│
├── 💻 frontend/          ← React UI (port 3000)
│   ├── src/
│   │   ├── App.tsx       ← Main component
│   │   ├── App.css       ← Styles
│   │   └── services/     ← API client
│   ├── public/
│   └── package.json
│
├── 🧠 pipeline/          ← Data preprocessing
├── 🎯 models/            ← Pre-trained ML models
├── 📊 datasets/          ← Training data
│
├── app.py                ← Old Streamlit (optional)
└── README.md             ← You are here
```

## Common Tasks

### Add a new API endpoint
Edit `backend/main.py`:
```python
@app.post("/your-endpoint")
async def your_endpoint(request: YourModel):
    # Your logic here
    return result
```

### Add a new React component
Create `frontend/src/components/YourComponent.tsx`:
```tsx
import React from 'react';
import './YourComponent.css';

export const YourComponent: React.FC = () => {
  return <div>Your component</div>;
};
```

### Update API client
Edit `frontend/src/services/apiClient.ts`

### Test an endpoint
Use Swagger UI: http://localhost:8000/docs

## Troubleshooting

**"Port 8000 already in use"**
```bash
# Find what's using it
lsof -i :8000
# Kill the process
kill -9 <PID>

# Or use a different port in main.py:
uvicorn main:app --port 8001
```

**"Cannot find module 'pipeline'"**
```bash
# Make sure you're in the correct directory
cd backend
python main.py
```

**"npm install fails"**
```bash
# Clear npm cache
npm cache clean --force
rm -rf node_modules package-lock.json
npm install
```

## Next Steps

1. ✅ Verify backend is working: http://localhost:8000/docs
2. ✅ Verify frontend is working: http://localhost:3000
3. 📊 Build the Three.js visualization in `frontend/src/components/OrbitalVisualization.tsx`
4. 🚀 Deploy to production (see DEPLOYMENT.md)

## Documentation

- **Backend Docs**: http://localhost:8000/docs
- **Full README**: README.md
- **Deployment**: DEPLOYMENT.md
- **Backend README**: backend/README.md
- **Frontend README**: frontend/README.md

## Need Help?

1. Check API docs: http://localhost:8000/docs
2. Check logs in terminal
3. Review backend/README.md or frontend/README.md
4. Check DEPLOYMENT.md for production setup

---

**That's it! You're ready to go! 🚀**
