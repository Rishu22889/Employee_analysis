# HR Analytics Platform

End-to-end HR analytics system for evaluating employee productivity, engagement, attrition risk, and performance trends using machine learning.

## Overview

This project provides a complete machine learning pipeline for HR analytics, from data processing to model deployment. It includes predictive models for employee attrition and performance, an interactive dashboard, and a production-ready API.

## Features

**Machine Learning**
- Attrition prediction using XGBoost and LightGBM
- Performance forecasting with Ridge Regression
- Employee engagement clustering with KMeans
- SHAP explainability for model interpretability
- MLflow experiment tracking and Optuna hyperparameter tuning

**API & Backend**
- FastAPI REST API with JWT authentication
- PostgreSQL database with SQLAlchemy ORM
- Automated PDF report generation
- Celery workers for batch processing
- Redis message broker

**Frontend**
- Streamlit interactive dashboard
- Real-time predictions
- Data visualizations

**Testing**
- Unit and integration tests with pytest
- Code coverage above 80% on core modules

## Dataset

IBM HR Analytics Employee Attrition Dataset
- 1,470 employee records
- 35 features including age, income, job role, satisfaction scores
- Target: Employee attrition (16.12% attrition rate)
- Location: `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`

## Project Structure

```
hr-analytics-platform/
├── src/hr_analytics/
│   ├── api/              # FastAPI application
│   ├── dashboard/        # Streamlit dashboard
│   ├── modeling/         # ML training and inference
│   ├── workers/          # Celery background tasks
│   ├── db/              # Database models
│   └── features/        # Feature engineering
├── tests/               # Unit and integration tests
├── notebooks/           # Jupyter notebooks for EDA
├── data/               # Raw data
└── docker-compose.yml  # Docker orchestration
```

## Quick Start

### Using Docker (Recommended)

1. Clone the repository and set up environment:
```bash
git clone <repository-url>
cd hr-analytics-platform
cp .env.example .env
```

2. Start all services:
```bash
docker-compose up --build
```

3. Train the models:
```bash
docker exec hr_analytics_api python -m hr_analytics.scripts.train_models
```

4. Access the applications:
- Dashboard: http://localhost:8501
- API Documentation: http://localhost:8000/docs
- API: http://localhost:8000

### Local Development

Requirements: Python 3.11+, PostgreSQL, Redis

1. Install dependencies:
```bash
pip install uv
uv sync --extra dev
```

2. Set up environment:
```bash
cp .env.example .env
# Edit .env with your database and Redis URLs
```

3. Train models:
```bash
uv run python -m hr_analytics.scripts.train_models
```

4. Start services (in separate terminals):
```bash
# API
uv run uvicorn hr_analytics.api.main:app --reload

# Dashboard
uv run streamlit run src/hr_analytics/dashboard/app.py

# Celery Worker
uv run celery -A hr_analytics.workers.celery_app.celery_app worker -l info

# Celery Beat
uv run celery -A hr_analytics.workers.celery_app.celery_app beat -l info
```

## API Usage

### Authentication

Get an access token:
```bash
curl -X POST "http://localhost:8000/token" \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}'
```

### Making Predictions

Use the token in your requests:
```bash
curl -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -X POST "http://localhost:8000/predict/attrition" \
  -d '{
    "Age": 35,
    "MonthlyIncome": 5000,
    "YearsAtCompany": 5,
    ...
  }'
```

### Available Endpoints

- `POST /token` - Get authentication token
- `POST /predict/attrition` - Predict employee attrition risk
- `POST /predict/performance` - Predict employee performance score
- `POST /cluster/engagement` - Cluster employees by engagement level
- `GET /report` - Generate workforce analytics PDF report

## Docker Services

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | FastAPI backend |
| Dashboard | 8501 | Streamlit UI |
| PostgreSQL | 5433 | Database |
| Redis | 6380 | Message broker |
| Celery Worker | - | Background tasks |
| Celery Beat | - | Task scheduler |

## Testing

Run the test suite:
```bash
uv run pytest
```

Run with coverage report:
```bash
uv run pytest --cov=hr_analytics --cov-report=html
```

## Development

### Code Quality

Linting and formatting:
```bash
uv run ruff check .
uv run ruff format .
```

### Makefile Commands

```bash
make install    # Install dependencies
make train      # Train models
make api        # Start API server
make dashboard  # Start dashboard
make test       # Run tests
```

## Documentation

- Dataset details: `docs/dataset_card.md`

## Acknowledgments

- IBM HR Analytics Dataset
- FastAPI, Streamlit, and the Python ML ecosystem
- MLflow and Optuna for experiment tracking
