.PHONY: run test

run:
	python -m src.run_pipeline

test:
	pytest -q
