.PHONY: install download train seed api dashboard test lint format docker-up docker-down

install:
	.venv/bin/pip install -e ".[dev]" pyarrow

download:
	bash scripts/download_data.sh

train:
	.venv/bin/python scripts/train_model.py

seed:
	.venv/bin/python scripts/seed_db.py

api:
	.venv/bin/uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8001

dashboard:
	.venv/bin/streamlit run src/dashboard/app.py --server.headless true

test:
	.venv/bin/pytest -v --cov=src --cov-report=term-missing

lint:
	.venv/bin/ruff check .
	.venv/bin/black --check .

format:
	.venv/bin/ruff check --fix .
	.venv/bin/black .

docker-up:
	docker-compose up --build

docker-down:
	docker-compose down
