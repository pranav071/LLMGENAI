# ModelLens AI — common workflows. Override the interpreter with `make PY=python ...`.
PY ?= .venv/bin/python
MODE ?= demo

.PHONY: setup demo test test-all lint format api app scenarios evaluate collect prepare annotate-export annotate-import indexes alignment clean-demo verify-catalog claims research-bundle

setup:            ## create .venv and install (CPU)
	bash scripts/setup.sh

demo:             ## build the synthetic demo end to end and print a recommendation
	$(PY) -m modellens.cli demo --rebuild

test:             ## fast tests (no network, no model downloads)
	$(PY) -m pytest -q -m "not slow and not network"

test-all:         ## includes slow tests that load MiniLM / DeBERTa checkpoints
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff check . --fix

api:
	$(PY) -m uvicorn api.main:app --reload

app:
	$(PY) -m streamlit run app/streamlit_app.py

scenarios:        ## write the 60 evaluation scenarios + blank gold sheet
	$(PY) -m modellens.cli make-scenarios

collect:          ## research data collection (catalog seed, providers, expert, public)
	$(PY) -m modellens.cli --mode research collect --source catalog
	$(PY) -m modellens.cli --mode research collect --source providers
	$(PY) -m modellens.cli --mode research collect --source expert
	$(PY) -m modellens.cli --mode research collect --source public
	$(PY) -m modellens.cli --mode research verify-catalog

verify-catalog:   ## re-check every catalog value's verbatim excerpt against the stored official page
	$(PY) -m modellens.cli --mode research verify-catalog

claims:           ## extract candidate claims + balanced review sheet (data/processed/claims_review.csv)
	$(PY) -m modellens.cli --mode research extract-claims

research-bundle:  ## zip non-git research data for teammates / Colab (data/processed, annotated, manifests)
	zip -qr modellens_research_data.zip data/processed data/annotated data/manifests data/evaluation data/raw/catalog/official_pages -x "*.lock" "*/_http_cache/*"
	@echo "wrote modellens_research_data.zip (share privately; contains collected third-party text)"

prepare:
	$(PY) -m modellens.cli --mode $(MODE) prepare-dataset

annotate-export:
	$(PY) -m modellens.cli --mode $(MODE) export-annotations

annotate-import:
	$(PY) -m modellens.cli --mode $(MODE) import-annotations

indexes:
	$(PY) -m modellens.cli --mode $(MODE) build-indexes

alignment:
	$(PY) -m modellens.cli --mode $(MODE) run-alignment

evaluate:
	$(PY) -m modellens.cli --mode $(MODE) evaluate --experiment all
