.PHONY: setup data test lint eval app ui

setup:
	pip install -e ".[dev,app]"

data:
	python -m retailpulse.data_gen --out data/retail.duckdb

test:
	pytest -q

lint:
	ruff check src tests eval app.py

eval: data
	python eval/run_eval.py

app: data
	streamlit run app.py

ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db
