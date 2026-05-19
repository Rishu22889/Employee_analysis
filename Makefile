PYTHON ?= uv run python

install:
	uv sync --extra dev

train:
	$(PYTHON) -m hr_analytics.scripts.train_models

api:
	$(PYTHON) -m uvicorn hr_analytics.api.main:app --reload --host 0.0.0.0 --port 8000

dashboard:
	$(PYTHON) -m streamlit run src/hr_analytics/dashboard/app.py

worker:
	$(PYTHON) -m celery -A hr_analytics.workers.celery_app.celery_app worker -l info

beat:
	$(PYTHON) -m celery -A hr_analytics.workers.celery_app.celery_app beat -l info

test:
	$(PYTHON) -m pytest
