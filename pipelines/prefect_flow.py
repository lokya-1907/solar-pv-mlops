"""Prefect orchestration: preprocessing -> feature store -> experiments -> tuning -> selection ->
locked-test evaluation -> registration/export.

Run:  python pipelines/prefect_flow.py
(If Prefect is not installed the same stages run as plain functions, so CI/offline use still works.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solarpv import data as D  # noqa: E402
from solarpv import training as T  # noqa: E402
from solarpv.tracking import Tracker  # noqa: E402

try:
    from prefect import flow, task
    HAVE_PREFECT = True
except Exception:  # pragma: no cover
    HAVE_PREFECT = False

    def task(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

    def flow(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


@task(name="generate-and-split-data", retries=1)
def t_data():
    return T.stage_data()


@task(name="fingerprint-datasets")
def t_fingerprint():
    return D.dataset_fingerprints()


@task(name="build-feature-store")
def t_features(splits):
    return str(T.stage_features(splits))


@task(name="explore-feature-sets")
def t_explore(splits, tracker, fps):
    return T.stage_experiments(splits, tracker, fps)


@task(name="tune-models")
def t_tune(splits, exp, tracker, fps):
    return T.stage_tuning(splits, exp, tracker, fps)


@task(name="select-evaluate-register")
def t_finalize(splits, cands, tracker, fps):
    return T.stage_select_and_finalize(splits, cands, tracker, fps)


@task(name="make-figures")
def t_figs(splits, cands, res):
    T.stage_figures(splits, cands, res)


@flow(name="solar-pv-training-flow", log_prints=True)
def solar_flow():
    tracker = Tracker()
    splits = t_data()
    fps = t_fingerprint()
    t_features(splits)
    exp = t_explore(splits, tracker, fps)
    cands = t_tune(splits, exp, tracker, fps)
    res = t_finalize(splits, cands, tracker, fps)
    t_figs(splits, cands, res)
    print("Selected:", res["best_label"])
    return res["meta"]["test_metrics_final"]


if __name__ == "__main__":
    print("Prefect available:", HAVE_PREFECT)
    print(solar_flow())
