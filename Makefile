# Run the whole project in order: `make all`
PY = uv run python

all: scripts report

scripts:
	$(PY) scripts/01-download-data.py
	$(PY) scripts/02-clean-data.py
	$(PY) scripts/03-explore-data.py
	$(PY) scripts/04-check-experiment.py
	$(PY) scripts/05-estimate-lift.py
	$(PY) scripts/06-fit-uplift-models.py
	$(PY) scripts/07-make-figures.py

report:
	quarto render report/memo.qmd
	quarto render report/report.qmd

.PHONY: all scripts report
