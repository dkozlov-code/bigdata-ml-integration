from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

import mlflow
from mlflow import MlflowClient
from training.features import FEATURES

MODEL = "NYCTaxiHourlyDemand"
ROOT = Path(__file__).resolve().parents[1]


class ForecastModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input):
        return self.model.predict(model_input)


def record(experiment, name, model, frame, params, metrics, register=False):
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if model is not None:
            columns = frame[FEATURES].astype(float)
            info = mlflow.pyfunc.log_model(
                name="forecast",
                python_model=ForecastModel(model),
                signature=infer_signature(columns, model.predict(columns)),
                input_example=columns.head(2),
                pip_requirements=[
                    f"{package}=={version(package)}"
                    for package in (
                        "mlflow",
                        "pandas",
                        "numpy",
                        "scikit-learn",
                        "river",
                        "duckdb",
                        "holidays",
                        "feast",
                    )
                ],
                code_paths=[str(ROOT / part) for part in ("training", "scripts", "feature_repo")],
            )
            if register:
                registered = mlflow.register_model(info.model_uri, MODEL, await_registration_for=30)
                return registered.version
    return None


def version(package):
    from importlib.metadata import version as installed_version

    return installed_version(package)


def lookup(alias):
    try:
        aliases = MlflowClient().get_registered_model(MODEL).aliases
        return aliases.get(alias)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None


def load(version_id):
    return mlflow.pyfunc.load_model(f"models:/{MODEL}/{version_id}")


def set_alias(alias, version_id):
    MlflowClient().set_registered_model_alias(MODEL, alias, version_id)
