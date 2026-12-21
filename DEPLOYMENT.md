# Deployment Guide

## Local Development

### Option 1: Manual Setup

**Terminal 1 - Backend:**
```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm install
npm start
```

**Access:**
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Option 2: Docker Compose

```bash
docker-compose up -d
```

Access:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000

## Production Deployment

### AWS Deployment

#### Backend (EC2 + RDS)

1. **Create EC2 Instance** (Ubuntu 22.04)
   ```bash
   # SSH into instance
   ssh -i your-key.pem ubuntu@your-instance-ip
   
   # Install Python, pip, git
   sudo apt update
   sudo apt install python3-pip python3-venv git -y
   
   # Clone repo
   git clone <your-repo> orbit_ml
   cd orbit_ml/backend
   
   # Setup
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   
   # Run with Gunicorn
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:8000 main:app
   ```

2. **Setup Reverse Proxy (Nginx)**
   ```bash
   sudo apt install nginx -y
   sudo nano /etc/nginx/sites-available/default
   ```
   
   Add:
   ```
   upstream backend {
     server localhost:8000;
   }
   
   server {
     listen 80;
     server_name your-domain.com;
     
     location / {
       proxy_pass http://backend;
       proxy_set_header Host $host;
     }
   }
   ```

#### Frontend (S3 + CloudFront)

1. **Build Frontend**
   ```bash
   cd frontend
   npm run build
   ```

2. **Upload to S3**
   ```bash
   aws s3 sync build/ s3://your-bucket/
   ```

3. **Create CloudFront Distribution**
   - Point to S3 bucket
   - Set origin as S3
   - Enable caching

### Docker to Production

**Build Images:**
```bash
docker build -t orbital-backend:latest ./backend
docker build -t orbital-frontend:latest ./frontend
```

**Push to Registry:**
```bash
# AWS ECR
aws ecr get-login-password | docker login --username AWS --password-stdin <your-registry>
docker tag orbital-backend:latest <your-registry>/orbital-backend:latest
docker push <your-registry>/orbital-backend:latest
```

**Deploy to ECS/Kubernetes:**
- Update docker-compose.yml with production settings
- Use AWS ECS or Kubernetes for orchestration

## Environment Variables

### Backend (.env)
```
DATABASE_URL=postgresql://user:password@localhost/orbital_db
SECRET_KEY=your-secret-key
CORS_ORIGINS=https://yourdomain.com
MODEL_PATH=/opt/models
CACHE_ENABLED=true
```

### Frontend (.env.production)
```
REACT_APP_API_URL=https://api.yourdomain.com
REACT_APP_ENV=production
```

## CI/CD Pipeline

### GitHub Actions Example

```yaml
name: Deploy

on:
  push:
    branches: [ main ]

jobs:
  build:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Build Backend
      run: |
        cd backend
        pip install -r requirements.txt
        pytest
    
    - name: Build Frontend
      run: |
        cd frontend
        npm install
        npm run build
    
    - name: Deploy to AWS
      run: |
        # Your deployment commands here
```

## Monitoring & Logging

### Application Monitoring
- **Backend**: Prometheus + Grafana
- **Frontend**: Sentry for error tracking
- **Database**: CloudWatch

### Logs
- Backend: `/var/log/orbital-backend.log`
- Frontend: CloudWatch Logs
- Database: RDS audit logs

## Security Checklist

- [ ] Enable HTTPS/SSL
- [ ] Set secure CORS origin
- [ ] Use environment variables for secrets
- [ ] Enable database encryption
- [ ] Set up VPC security groups
- [ ] Enable API rate limiting
- [ ] Regular security updates
- [ ] Database backups enabled
- [ ] WAF (Web Application Firewall) enabled
- [ ] DDoS protection (CloudFront/Shield)

## Performance Optimization

### Backend
- [ ] Enable caching (Redis)
- [ ] Database query optimization
- [ ] API response compression
- [ ] Load balancing
- [ ] CDN for static assets

### Frontend
- [ ] Code splitting
- [ ] Lazy loading
- [ ] Image optimization
- [ ] Service Workers
- [ ] CSS/JS minification

## Troubleshooting

**Backend won't start:**
```bash
# Check logs
python main.py --debug

# Check port in use
lsof -i :8000

# Check dependencies
pip list | grep -i requirements
```

**Frontend not connecting to API:**
- Check CORS settings
- Verify API_URL environment variable
- Check network tab in DevTools
- Verify backend is running

**Database connection issues:**
- Check connection string
- Verify credentials
- Check network security groups
- Ensure database is running

## Support

For issues or questions:
1. Check GitHub Issues
2. Review logs
3. Contact the team
