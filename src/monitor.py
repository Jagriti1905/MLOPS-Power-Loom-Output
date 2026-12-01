"""Monitor drift, retrain v2, and produce holdout predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp026.clean import clean


BASE_DIR = Path(__file__).resolve().parent.parent
PARAMS_PATH = BASE_DIR / "params.yaml"
FEATURES = [
    "loom_age_yr",
    "thread_count",
    "power_cuts_min",
    "weaver_exp_yr",
    "humidity_pct",
    "shift_hours",
    "fabric",
    "shed",
]
NUMERIC_FEATURES = FEATURES[:6]
CATEGORICAL_FEATURES = FEATURES[6:]
TARGET = "metres_per_shift"


def load_params() -> dict:
    with PARAMS_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def make_pipeline(params: dict) -> Pipeline:
    model_params = params["models"]["gradient_boosting"]
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    estimator = GradientBoostingRegressor(
        n_estimators=model_params["n_estimators"],
        max_depth=model_params["max_depth"],
        learning_rate=model_params["learning_rate"],
        random_state=params["training"]["random_state"],
    )
    return Pipeline([("preprocessing", preprocessing), ("model", estimator)])


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Calculate PSI with decile cut points derived from cleaned train data."""
    expected = pd.to_numeric(expected, errors="coerce").dropna().to_numpy()
    actual = pd.to_numeric(actual, errors="coerce").dropna().to_numpy()
    if expected.size == 0 or actual.size == 0:
        raise ValueError("PSI inputs must contain numeric observations")

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size == 1:
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5], dtype=float)
    edges[0], edges[-1] = -np.inf, np.inf

    expected_counts = np.histogram(expected, bins=edges)[0].astype(float)
    actual_counts = np.histogram(actual, bins=edges)[0].astype(float)
    epsilon = 1e-6
    expected_pct = (expected_counts + epsilon) / (
        expected_counts.sum() + epsilon * len(expected_counts)
    )
    actual_pct = (actual_counts + epsilon) / (
        actual_counts.sum() + epsilon * len(actual_counts)
    )
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def log_model_run(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    run_name: str,
    data_sha256: str,
    params: dict,
    metrics: dict[str, float],
) -> str:
    model.fit(X, y)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "data_sha256": data_sha256,
                "model": "GradientBoostingRegressor",
                "n_estimators": params["models"]["gradient_boosting"]["n_estimators"],
                "max_depth": params["models"]["gradient_boosting"]["max_depth"],
                "learning_rate": params["models"]["gradient_boosting"]["learning_rate"],
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle"
        )
        return run.info.run_id


def main() -> None:
    params = load_params()
    data_dir = BASE_DIR / "data" / "raw"
    train_path = data_dir / "train.csv"
    later_path = data_dir / "later.csv"
    holdout_path = data_dir / "holdout_features.csv"
    data_sha256 = hashlib.sha256(train_path.read_bytes()).hexdigest()

    train_raw = pd.read_csv(train_path)
    train = clean(train_raw)
    later = pd.read_csv(later_path).sort_values("date", kind="mergesort").reset_index(drop=True)
    holdout = pd.read_csv(holdout_path)
    for name, frame, require_target in [
        ("train.csv", train, True),
        ("later.csv", later, True),
        ("holdout_features.csv", holdout, False),
    ]:
        required = set(FEATURES) | ({TARGET} if require_target else {"record_id"})
        if not required.issubset(frame.columns):
            raise ValueError(f"{name} is missing required columns: {required - set(frame.columns)}")

    psi_scores = {feature: psi(train[feature], later[feature]) for feature in NUMERIC_FEATURES}
    most_drifted = max(psi_scores, key=psi_scores.get)

    check_count = int(len(later) * 0.30)
    later_train = later.iloc[: len(later) - check_count]
    later_check = later.iloc[len(later) - check_count :]
    if later_check.empty:
        raise ValueError("later.csv needs enough rows for the 30% check split")

    v1 = make_pipeline(params)
    v1.fit(train[FEATURES], train[TARGET])
    mae_by_group = {
        str(group): float(
            mean_absolute_error(group_df[TARGET], v1.predict(group_df[FEATURES]))
        )
        for group, group_df in later.groupby("shed", sort=True)
    }
    worst_served = max(mae_by_group, key=mae_by_group.get)
    v1_check_mae = float(
        mean_absolute_error(later_check[TARGET], v1.predict(later_check[FEATURES]))
    )

    combined = pd.concat([train, later_train], ignore_index=True, sort=False)
    v2 = make_pipeline(params)
    v2.fit(combined[FEATURES], combined[TARGET])
    v2_check_mae = float(
        mean_absolute_error(later_check[TARGET], v2.predict(later_check[FEATURES]))
    )
    promote_v2 = v2_check_mae <= v1_check_mae * 0.92

    tracking_uri = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = f"{params['mlflow']['experiment_name']}-stage4"
    artifact_dir = BASE_DIR / "mlflow_artifacts_stage4"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(experiment_name)

    v1_run_id = log_model_run(
        v1,
        train[FEATURES],
        train[TARGET],
        "v1_train_only",
        data_sha256,
        params,
        {
            "mae_later": float(mean_absolute_error(later[TARGET], v1.predict(later[FEATURES]))),
            "mae_check": v1_check_mae,
        },
    )
    v2_run_id = log_model_run(
        v2,
        combined[FEATURES],
        combined[TARGET],
        "v2_train_plus_first_70pct_later",
        data_sha256,
        params,
        {"mae_check": v2_check_mae},
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    model_name = params["mlflow"]["registered_model_name"]
    current = client.get_model_version_by_alias(model_name, "champion")
    champion_version = int(current.version)
    champion_model = joblib.load(BASE_DIR / "models" / "model.joblib")
    champion_source = "existing champion"
    if promote_v2:
        registered = mlflow.register_model(f"runs:/{v2_run_id}/model", model_name)
        client.set_registered_model_alias(model_name, "champion", registered.version)
        champion_version = int(registered.version)
        champion_model = v2
        champion_source = "promoted v2"

    output = pd.DataFrame(
        {
            "record_id": holdout["record_id"],
            "prediction": champion_model.predict(holdout[FEATURES]),
        }
    )
    if len(output) != len(holdout) or list(output.columns) != ["record_id", "prediction"]:
        raise RuntimeError("Holdout predictions do not match the required schema")
    prediction_path = BASE_DIR / "predictions" / "holdout_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(prediction_path, index=False)
    if promote_v2:
        joblib.dump(v2, BASE_DIR / "models" / "model.joblib")

    findings_path = BASE_DIR / "reports" / "findings.yaml"
    findings = yaml.safe_load(findings_path.read_text(encoding="utf-8"))
    findings["tracking"].update(
        {
            "experiment_name": experiment_name,
            "best_run_id": v1_run_id,
            "registered_model_name": model_name,
            "champion_version": champion_version,
        }
    )
    findings["monitoring"] = {
        "psi": {name: round(value, 6) for name, value in psi_scores.items()},
        "most_drifted_feature": most_drifted,
        "mae_by_group": {name: round(value, 6) for name, value in mae_by_group.items()},
        "worst_served_group": worst_served,
        "mae_v1_on_check": round(v1_check_mae, 6),
        "mae_v2_on_check": round(v2_check_mae, 6),
        "decision": "promote" if promote_v2 else "keep",
    }
    findings_path.write_text(
        yaml.safe_dump(findings, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    report = {
        "data_sha256": data_sha256,
        "train_rows_after_cleaning": len(train),
        "later_rows": len(later),
        "later_train_rows": len(later_train),
        "later_check_rows": len(later_check),
        "psi": psi_scores,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served,
        "mae_v1_on_check": v1_check_mae,
        "mae_v2_on_check": v2_check_mae,
        "promotion_threshold_mae": v1_check_mae * 0.92,
        "decision": "promote" if promote_v2 else "keep",
        "v1_run_id": v1_run_id,
        "v2_run_id": v2_run_id,
        "experiment_name": experiment_name,
        "champion_version": champion_version,
        "holdout_rows": len(output),
        "holdout_model": champion_source,
    }
    (BASE_DIR / "reports" / "stage4_monitoring.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
