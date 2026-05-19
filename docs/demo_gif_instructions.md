# Demo GIF Instructions

1. Start services:
   - `cp .env.example .env`
   - `docker-compose up --build`
2. Open API docs at `http://localhost:8000/docs`.
3. Generate token from `/token`.
4. Call:
   - `POST /predict/attrition`
   - `POST /predict/performance`
   - `POST /cluster/engagement`
   - `GET /report`
5. Open dashboard at `http://localhost:8501`.
6. Record 20-30 second clips for:
   - KPI cards and filters
   - Attrition trend and heatmap
   - SHAP waterfall and recommendations panel
7. Stitch clips with any recorder into `docs/demo.gif`.
