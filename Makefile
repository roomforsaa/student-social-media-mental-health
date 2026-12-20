.PHONY: install run test

install:
	pip install -e ".[dev]"

run:
	python scripts/run_experiment.py --data data/raw/student_social_media_mental_health.csv --output results

test:
	pytest -q
