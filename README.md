# Solar PV – Next-Hour Average AC Output (kW): End-to-End MLOps

Regression of `solar_output_kw` from 8 forecast/equipment inputs. Metric: RMSE (primary), MAE, R².

| Item | Result |
|---|---|
| Selected model | log-link GLM (Tweedie power 0) on engineered log features (`FS_D_logs`) |
| Locked test, pooled (n=240) | RMSE 8.33 kW · MAE 6.45 · R² 0.966  (Ridge baseline: RMSE 15.76) |
| Locked test V1 / V2 | RMSE 7.50 / 9.78 |
| Fresh unseen records (n=3000, new seeds, via `predict.py`) | RMSE 8.91 · R² 0.966 (noise floor σ = 9) |

## Layout
```
data/raw/solar_v1.csv, solar_v2.csv     raw versioned datasets   data/splits/split_assignment.csv
scripts/generate_data.py                generator (V1 seed 42, V2 seed 43)
solarpv/                                config, data, features (feature-store logic), modeling, tracking, training, inference
feature_store/                          features_v1.csv + feature_registry.json
pipelines/prefect_flow.py               Prefect orchestration
models/                                 final_pipeline.joblib (FROZEN), baseline_ridge.joblib, model_metadata.json
api/main.py                             FastAPI: /predict, /health
predict.py                              --input CSV --output CSV  -> record_id, prediction
tests/                                  valid + invalid input tests, feature-consistency, leakage, CLI tests
.github/workflows/ci.yml                GitHub Actions
reports/                                metrics, figures, experiment log, Solar_PV_MLOps_Report.pdf
```

## Quick start
```bash
pip install -r requirements.txt
python predict.py --input new_records.csv --output predictions.csv   # uses frozen model
python scripts/generate_data.py                                      # regenerate datasets
python pipelines/prefect_flow.py                                     # preprocess→features→train→tune→track→register→test
mlflow ui --backend-store-uri sqlite:///mlflow.db                    # inspect experiments / registry
uvicorn api.main:app --port 8000                                     # serve
python scripts/api_client_demo.py                                    # 2 valid + 1 invalid request (requests client)
pytest -v                                                            # CI tests
python scripts/build_report.py                                       # rebuild PDF
```
`predict.py` only needs `requirements-predict.txt`. If the pickle cannot be loaded (different scikit-learn), it rebuilds the identical model deterministically from the committed data + metadata.

## Method summary
* **Data**: generated exactly per spec; monsoon V2 replaces a,b,g,c draws. 60/20/20 split per version (seed 21); models train on pooled V1+V2 train.
* **Preprocessing**: `FeatureBuilder → StandardScaler → NonNegativeRegressor` in one sklearn Pipeline, fitted on training data only.
* **Features**: 12 derived, generic domain features (effective irradiance, temp excess, soiling/shading loss, capacity-scaled terms, log factors). Never uses target, noise, or the simulator equation. Four alternative feature sets compared.
* **Models**: Ridge (baseline), Random Forest, HistGradientBoosting, MLP, SVR, log-link GLM; 5-fold CV tuning on train; **selection on validation RMSE only**; refit on train+val; locked test used once.
* **Rejected inputs**: irradiance < 0 and inverter efficiency > 99 → HTTP 422 (API), NaN + warning (predict.py).

## Honest note about the build environment
The repository was produced in an offline sandbox: data, features, training, selection, test evaluation, `predict.py`, validation and the frozen model were executed and verified there; **MLflow, Prefect, FastAPI and GitHub Actions code could not be executed there**. Run `make all` once locally (or let CI run) to create `mlflow.db`, Prefect run history and live API outputs, then commit them and rebuild the report (`python scripts/build_report.py`).
