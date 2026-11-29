install:
	python -m pip install -r backend/requirements.txt

install-ml:
	python -m pip install -r backend/requirements-ml.txt

api:
	uvicorn backend.app.main:app --reload --port 8000

dashboard:
	streamlit run frontend/app.py

test:
	pytest -q
