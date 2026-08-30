.PHONY: install index test lint format api ui docker-build docker-run

install:
	pip install -r requirements.txt

index:
	python scripts/build_index.py

test:
	pytest -v

lint:
	ruff check src app scripts tests

format:
	black src app scripts tests

api:
	uvicorn src.api.main:app --reload --port 8000

ui:
	streamlit run app/streamlit_app.py

docker-build:
	docker build -t rag-compliance-assistant .

docker-run:
	docker run -p 8000:8000 --env-file .env rag-compliance-assistant
