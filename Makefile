.PHONY: install test smoke api ui eval-vidore eval-qa

install:            ## CPU dev install
	pip install -e ".[dev,api,ui]"

test:
	pytest -q

smoke:              ## end-to-end CPU run on synthetic reports
	python scripts/make_synthetic_reports.py --out data/synthetic --n 3
	python -m mmrag.cli ingest data/synthetic/pdfs
	python -m eval.qa_accuracy data/synthetic/qa.jsonl --out results/cpu_smoke

api:
	uvicorn mmrag.api:app --host 0.0.0.0 --port 8000

ui:
	streamlit run app/streamlit_app.py

eval-vidore:        ## GPU
	python -m eval.vidore_retrieval --datasets vidore/tatdqa_test vidore/shiftproject_test --methods colqwen2 bm25_ocr

eval-qa:            ## GPU, after ingesting data/reports/
	MMRAG_EMBEDDER=colqwen2 MMRAG_GENERATOR=qwen_vl python -m eval.qa_accuracy data/qa/annual_reports_qa.jsonl
