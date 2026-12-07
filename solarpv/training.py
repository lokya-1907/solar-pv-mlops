"""Pipeline stages (called by the Prefect flow, or sequentially via `python -m solarpv.training`)."""
import hashlib
import json
import platform
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV

from . import config as C
from . import data as D
from .features import FEATURE_SETS, write_feature_store
from .metrics import regression_metrics
from .modeling import base_estimators, build_pipeline, search_spaces
from .tracking import Tracker

warnings.filterwarnings("ignore")
X_COLS = C.RAW_FEATURES


# --------------------------------------------------------------------------- stages
def stage_data() -> dict:
    """Ensure raw CSVs exist, build deterministic splits, save split assignment + fingerprints."""
    if not all((C.RAW_DIR / c["file"]).exists() for c in C.DATASETS.values()):
        sys.path.insert(0, str(C.ROOT / "scripts"))
        import generate_data
        generate_data.main()
    splits = D.load_all_splits()
    D.save_split_assignment(splits)
    return splits


def stage_features(splits: dict, feature_set: str = "FS_D_logs"):
    return write_feature_store(splits, feature_set, "v1")


def _fit_eval(estimator, fs, tr, va):
    pipe = build_pipeline(estimator, fs).fit(tr[X_COLS], tr[C.TARGET])
    return pipe, regression_metrics(va[C.TARGET], pipe.predict(va[X_COLS]))


def _data_tags(fps):
    return {"data_version_V1": "V1:seed42:n800", "data_version_V2": "V2:seed43:n400",
            "sha256_V1": fps["V1"][:16], "sha256_V2": fps["V2"][:16],
            "train_data": "pooled V1+V2 train (60%)", "split_seed": C.SPLIT_SEED}


def stage_experiments(splits, tracker: Tracker, fps) -> pd.DataFrame:
    """Compare every algorithm x feature-set combination with default params (validation only)."""
    tr, va = D.pool(splits, "train"), D.pool(splits, "val")
    rows = []
    for fs in FEATURE_SETS:
        for name, est in base_estimators().items():
            t = time.time()
            _, m = _fit_eval(est, fs, tr, va)
            m_log = {f"val_{k}": v for k, v in m.items()}
            tracker.log_run(f"explore|{name}|{fs}", {"model": name, "feature_set": fs, "stage": "explore",
                            "tuned": False, "n_train": len(tr)}, m_log, _data_tags(fps))
            rows.append({"model": name, "feature_set": fs, **m, "fit_s": round(time.time() - t, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(C.REPORT_DIR / "feature_set_comparison.csv", index=False)
    return df


def _tune(name, fs, tr):
    kind, space, n_iter = search_spaces()[name]
    pipe = build_pipeline(base_estimators()[name], fs)
    cv = KFold(5, shuffle=True, random_state=C.RANDOM_STATE)
    if kind == "grid":
        s = GridSearchCV(pipe, space, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    else:
        s = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=cv, random_state=C.RANDOM_STATE,
                               scoring="neg_root_mean_squared_error", n_jobs=-1)
    s.fit(tr[X_COLS], tr[C.TARGET])
    return s


def stage_tuning(splits, exp_df, tracker: Tracker, fps) -> dict:
    """Tune candidates with 5-fold CV on TRAIN only; score on validation. Returns candidate dict."""
    tr, va = D.pool(splits, "train"), D.pool(splits, "val")
    best_fs = exp_df.loc[exp_df.groupby("model")["rmse"].idxmin()].set_index("model")["feature_set"].to_dict()
    cands = {}
    plan = [("ridge_baseline", "ridge", "FS_A_raw")] + [
        (n, n, best_fs[n]) for n in base_estimators() if n != "ridge"]
    for label, name, fs in plan:
        if name in search_spaces():
            s = _tune(name, fs, tr)
            pipe, params = s.best_estimator_, {k.replace("model__estimator__", ""): v
                                               for k, v in s.best_params_.items()}
            cv_rmse = -s.best_score_
        else:
            pipe, _ = _fit_eval(base_estimators()[name], fs, tr, va)
            params, cv_rmse = {}, float("nan")
        m = regression_metrics(va[C.TARGET], pipe.predict(va[X_COLS]))
        for v in C.DATASETS:   # per-version validation metrics (informational)
            mv = regression_metrics(splits[v]["val"][C.TARGET], pipe.predict(splits[v]["val"][X_COLS]))
            m[f"rmse_{v}"] = mv["rmse"]
        tracker.log_run(f"tuned|{label}", {"model": name, "label": label, "feature_set": fs,
                        "stage": "tuned", "tuned": name in search_spaces(), "cv_folds": 5, **params},
                        {**{f"val_{k}": v for k, v in m.items()}, "cv_rmse_train": cv_rmse}, _data_tags(fps))
        cands[label] = {"pipeline": pipe, "model": name, "feature_set": fs, "params": params,
                        "val": m, "cv_rmse": cv_rmse}
        print(f"  {label:16s} fs={fs:14s} val RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R2={m['r2']:.4f}")
    pd.DataFrame([{"candidate": k, "model": v["model"], "feature_set": v["feature_set"],
                   "cv_rmse_train": v["cv_rmse"], **v["val"]} for k, v in cands.items()]
                 ).sort_values("rmse").to_csv(C.REPORT_DIR / "model_comparison_validation.csv", index=False)
    return cands


def _jsonable(p):
    out = {}
    for k, v in p.items():
        if isinstance(v, (np.integer,)): v = int(v)
        elif isinstance(v, (np.floating,)): v = float(v)
        elif isinstance(v, tuple): v = list(v)
        if isinstance(v, (int, float, str, bool, list)) or v is None:
            out[k] = v
    return out


def _test_report(pipe, splits):
    res = {}
    for label, vs in {"V1": ["V1"], "V2": ["V2"], "pooled": ["V1", "V2"]}.items():
        te = D.pool(splits, "test", vs)
        res[label] = {**regression_metrics(te[C.TARGET], pipe.predict(te[X_COLS])), "n": len(te)}
    return res


def stage_select_and_finalize(splits, cands, tracker: Tracker, fps) -> dict:
    """Select by validation RMSE ONLY, refit on train+val, evaluate once on locked test, register."""
    best_label = min(cands, key=lambda k: cands[k]["val"]["rmse"])
    best = cands[best_label]
    trval = pd.concat([D.pool(splits, "train"), D.pool(splits, "val")], ignore_index=True)
    final = clone(best["pipeline"]).fit(trval[X_COLS], trval[C.TARGET])
    baseline = clone(cands["ridge_baseline"]["pipeline"]).fit(trval[X_COLS], trval[C.TARGET])
    test_final, test_base = _test_report(final, splits), _test_report(baseline, splits)

    C.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, C.FINAL_MODEL_PATH)
    joblib.dump(baseline, C.MODEL_DIR / "baseline_ridge.joblib")
    est_params = _jsonable(best["pipeline"].named_steps["model"].estimator_.get_params(deep=False))
    sha = hashlib.sha256(open(C.FINAL_MODEL_PATH, "rb").read()).hexdigest()
    meta = {
        "frozen": True, "model_name": C.MODEL_NAME, "selected_candidate": best_label,
        "algorithm": best["model"], "feature_set": best["feature_set"],
        "estimator_params": est_params, "trained_on": "V1+V2 train+validation (80%)",
        "selection_rule": "lowest pooled validation RMSE; locked test used once after selection",
        "validation_metrics_train_only_fit": best["val"], "test_metrics_final": test_final,
        "test_metrics_baseline_ridge": test_base, "data_sha256": fps,
        "model_sha256": sha, "sklearn": sklearn.__version__, "python": platform.python_version(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (C.MODEL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    (C.REPORT_DIR / "test_metrics.json").write_text(json.dumps(
        {"final": {"name": best_label, **test_final}, "baseline_ridge": test_base}, indent=2))

    flat = {f"test_{v}_{k}": x for v, d in test_final.items() for k, x in d.items() if k != "n"}
    flat.update({f"val_{k}": x for k, x in best["val"].items()})
    info = tracker.log_run(f"FINAL|{best_label}", {"model": best["model"], "feature_set": best["feature_set"],
                           "stage": "final_refit_train+val", **est_params}, flat,
                           {**_data_tags(fps), "role": "champion", "model_sha256": sha[:16]},
                           artifacts=[C.MODEL_DIR / "model_metadata.json",
                                      C.REPORT_DIR / "model_comparison_validation.csv"],
                           model=final, register_as=C.MODEL_NAME)
    tracker.log_run("BASELINE|ridge", {"model": "ridge", "feature_set": "FS_A_raw", "stage": "baseline_test"},
                    {f"test_{v}_{k}": x for v, d in test_base.items() for k, x in d.items() if k != "n"},
                    _data_tags(fps))
    meta["mlflow"] = info
    (C.MODEL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    return {"best_label": best_label, "meta": meta, "final": final, "baseline": baseline}


def stage_figures(splits, cands, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.REPORT_DIR.joinpath("figures").mkdir(parents=True, exist_ok=True)
    te = D.pool(splits, "test")
    pred = result["final"].predict(te[X_COLS])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for v, c in zip(C.DATASETS, ["tab:blue", "tab:orange"]):
        m = te["data_version"] == v
        ax[0].scatter(te.loc[m, C.TARGET], pred[m], s=12, alpha=.7, c=c, label=v)
    lim = [0, te[C.TARGET].max() * 1.05]
    ax[0].plot(lim, lim, "k--", lw=1); ax[0].set(xlabel="Actual kW", ylabel="Predicted kW", title="Locked test: actual vs predicted")
    ax[0].legend()
    ax[1].hist(te[C.TARGET] - pred, bins=30, color="tab:green"); ax[1].set(title="Test residuals (kW)", xlabel="actual - predicted")
    plt.tight_layout(); plt.savefig(C.REPORT_DIR / "figures" / "test_pred_vs_actual.png", dpi=130); plt.close()

    comp = pd.read_csv(C.REPORT_DIR / "model_comparison_validation.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(comp["candidate"][::-1], comp["rmse"][::-1], color="tab:purple")
    ax.set(xlabel="Validation RMSE (kW)", title="Model comparison (lower is better)")
    plt.tight_layout(); plt.savefig(C.REPORT_DIR / "figures" / "model_comparison.png", dpi=130); plt.close()

    fs = pd.read_csv(C.REPORT_DIR / "feature_set_comparison.csv").pivot(index="model", columns="feature_set", values="rmse")
    fig, ax = plt.subplots(figsize=(7, 3.6)); fs.plot.bar(ax=ax); ax.set_ylabel("Validation RMSE (kW)")
    ax.set_title("Feature-set comparison (default params)"); plt.xticks(rotation=30, ha="right")
    plt.tight_layout(); plt.savefig(C.REPORT_DIR / "figures" / "feature_set_comparison.png", dpi=130); plt.close()


def fit_final_from_raw():
    """Deterministically rebuild the frozen model from raw data + metadata (used as a fallback by
    predict.py when the pickled model cannot be loaded, e.g. scikit-learn version mismatch)."""
    meta = json.loads((C.MODEL_DIR / "model_metadata.json").read_text())
    est = base_estimators()[meta["algorithm"]]
    params = {k: (tuple(v) if k == "hidden_layer_sizes" else v) for k, v in meta["estimator_params"].items()}
    est.set_params(**params)
    splits = D.load_all_splits()
    trval = pd.concat([D.pool(splits, "train"), D.pool(splits, "val")], ignore_index=True)
    return build_pipeline(est, meta["feature_set"]).fit(trval[X_COLS], trval[C.TARGET])


def run_all(verbose=True) -> dict:
    """Sequential (non-Prefect) execution of all stages."""
    tracker = Tracker()
    splits = stage_data()
    fps = D.dataset_fingerprints()
    stage_features(splits)
    exp = stage_experiments(splits, tracker, fps)
    cands = stage_tuning(splits, exp, tracker, fps)
    res = stage_select_and_finalize(splits, cands, tracker, fps)
    stage_figures(splits, cands, res)
    if verbose:
        print("SELECTED:", res["best_label"]); print(json.dumps(res["meta"]["test_metrics_final"], indent=1))
        print("BASELINE:", json.dumps(res["meta"]["test_metrics_baseline_ridge"], indent=1))
    return res


if __name__ == "__main__":
    run_all()
