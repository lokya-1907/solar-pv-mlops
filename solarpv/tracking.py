"""Experiment tracking. Always writes a local JSONL log (reports/experiment_log.jsonl) and,
when MLflow is installed, mirrors every run to MLflow (SQLite store + model registry)."""
import json
import time
import warnings

from . import config as C

try:  # MLflow is optional at import time so that predict.py / tests stay lightweight
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    HAVE_MLFLOW = True
except Exception:  # pragma: no cover
    HAVE_MLFLOW = False

TRACKING_URI = f"sqlite:///{(C.ROOT / 'mlflow.db').as_posix()}"
LOG_PATH = C.REPORT_DIR / "experiment_log.jsonl"


def _flat(d):
    return {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in d.items()}


class Tracker:
    def __init__(self, reset_local_log: bool = True):
        C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
        if reset_local_log and LOG_PATH.exists():
            LOG_PATH.unlink()
        self.mlflow_ok = False
        if HAVE_MLFLOW:
            try:
                mlflow.set_tracking_uri(TRACKING_URI)
                if mlflow.get_experiment_by_name(C.EXPERIMENT_NAME) is None:
                    mlflow.create_experiment(C.EXPERIMENT_NAME,
                                             artifact_location=(C.ROOT / "mlartifacts").as_uri())
                mlflow.set_experiment(C.EXPERIMENT_NAME)
                self.mlflow_ok = True
            except Exception as e:  # pragma: no cover
                warnings.warn(f"MLflow disabled: {e}")

    def log_run(self, run_name, params, metrics, tags=None, artifacts=(), model=None,
                register_as=None):
        rec = {"run_name": run_name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "params": _flat(params), "metrics": metrics, "tags": _flat(tags or {})}
        with open(LOG_PATH, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        info = {}
        if not self.mlflow_ok:
            return info
        try:
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.log_params({k: str(v)[:250] for k, v in _flat(params).items()})
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
                mlflow.set_tags(_flat(tags or {}))
                for a in artifacts:
                    mlflow.log_artifact(str(a))
                if model is not None:
                    try:
                        mlflow.sklearn.log_model(model, name="model",
                                                 registered_model_name=register_as)
                    except TypeError:  # older MLflow
                        mlflow.sklearn.log_model(model, artifact_path="model",
                                                 registered_model_name=register_as)
                    if register_as:
                        client = MlflowClient()
                        versions = client.search_model_versions(f"name='{register_as}'")
                        latest = max(int(v.version) for v in versions)
                        client.set_registered_model_alias(register_as, "champion", str(latest))
                        info = {"registered_model": register_as, "version": latest}
                info["run_id"] = run.info.run_id
        except Exception as e:  # pragma: no cover
            warnings.warn(f"MLflow logging failed for {run_name}: {e}")
        return info
