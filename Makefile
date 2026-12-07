.PHONY: data train flow test serve api-demo verify report all
data:      ; python scripts/generate_data.py
train:     ; python -m solarpv.training
flow:      ; python pipelines/prefect_flow.py
test:      ; pytest -v
serve:     ; uvicorn api.main:app --host 0.0.0.0 --port 8000
api-demo:  ; python scripts/api_client_demo.py
verify:    ; python scripts/verify_unseen.py
report:    ; python scripts/build_report.py
all: data flow verify test report
