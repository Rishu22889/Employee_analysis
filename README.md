# HR Analytics Platform (IBM HR Dataset)

End-to-end HR analytics system that evaluates employee productivity, engagement, attrition risk, and performance trends.

## What this project delivers
- EDA + modeling notebook: `notebooks/hr_analytics_end_to_end.ipynb`
- Feature engineering + predictive pipelines (XGBoost, LightGBM, Ridge, KMeans)
- SHAP explainability for all models
- MLflow experiment tracking + Optuna tuning
- FastAPI service with JWT auth and endpoints:
  - `POST /predict/attrition`
  - `POST /predict/performance`
  - `POST /cluster/engagement`
  - `GET /report`
- SQLAlchemy ORM + PostgreSQL persistence
- Celery + Redis nightly batch scoring
- Streamlit decision dashboard
- Pytest unit + integration tests with coverage gate (`>80%` on core modules)

## Dataset
- Source file: `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`
- 1,470 rows, 35 columns
- Attrition class imbalance: ~16.12% `Yes`
- Dataset details: `docs/dataset_card.md`

## Architecture Diagram
See `docs/architecture.mmd`.

```mermaid
flowchart LR
    A[IBM HR CSV] --> B[Feature Engineering Pipeline]
    B --> C[Model Training]
    C --> D[Artifacts]
    D --> E[FastAPI]
    D --> F[Streamlit Dashboard]
    E --> G[(PostgreSQL)]
    E --> H[(Redis/Celery)]
```

## Project Structure
- `src/hr_analytics/modeling`: training, tuning, explainability
- `src/hr_analytics/api`: FastAPI app, schemas, auth, routers
- `src/hr_analytics/dashboard`: Streamlit dashboard
- `src/hr_analytics/workers`: Celery batch scoring
- `tests`: unit and integration tests
- `docs`: dataset card, architecture, Loom script, blog draft

## Quickstart (local)
1. Copy env file:
   - `cp .env.example .env`
2. Install dependencies:
   - `uv sync --extra dev`
3. Run training pipeline:
   - `uv run python -m hr_analytics.scripts.train_models`
4. Start API:
   - `uv run uvicorn hr_analytics.api.main:app --reload`
5. Start dashboard:
   - `uv run streamlit run src/hr_analytics/dashboard/app.py`

## Docker setup
- Start full stack:
  - `docker-compose up --build`

Services:
- FastAPI: `http://localhost:8000`
- Streamlit: `http://localhost:8501`
- PostgreSQL: `localhost:5432`
- Redis: `localhost:6379`

## Testing
- Run test suite:
  - `uv run pytest`

## API usage
1. Get token:
   - `POST /token` with JSON:
     - `{"username":"admin","password":"admin123"}`
2. Pass bearer token to prediction/report endpoints.

## Workforce report endpoint
- `GET /report` generates PDF at `artifacts/reports/workforce_analytics_report.pdf`.

## Portfolio assets
- Loom script: `docs/loom_script.md`
- Demo GIF checklist: `docs/demo_gif_instructions.md`
- Blog draft: `docs/blog_post.md`

## Notes
- Monthly trend uses a synthetic timeline because IBM HR data is a static snapshot.
- For full production security, rotate secrets and replace demo user management.
