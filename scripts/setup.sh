#!/bin/bash
# scripts/setup.sh - Complete project setup

echo "🚀 Setting up Orbital Debris Risk AI..."

# Backend setup
echo "📦 Setting up backend..."
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd ..

# Frontend setup
echo "📦 Setting up frontend..."
cd frontend
npm install
cd ..

echo ""
echo "✅ Setup complete!"
echo ""
echo "To run the project:"
echo ""
echo "Backend:"
echo "  cd backend && source venv/bin/activate && python main.py"
echo ""
echo "Frontend (in another terminal):"
echo "  cd frontend && npm start"
echo ""
echo "API Documentation: http://localhost:8000/docs"
echo "Frontend: http://localhost:3000"
