"""Record a training run in MLflow, register the model, and promote it if it earns it.

This is the only module that imports MLflow (a development dependency).
Everything is stored locally: mlflow.db holds the records and mlruns/ holds the files.
"""

import os
import subprocess
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version as installed_version
from pathlib import Path

import pandas as pd

# MLflow sends usage data by default. This must be set before it is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from credit_zero.models.champion import AUC_METRIC, PDModel, decide_promotion

EXPERIMENT = "credit-zero"
MODEL_NAME = "credit-zero-pd"
CHAMPION = "champion"


class MLflowPDModel(mlflow.pyfunc.PythonModel):
    """Lets MLflow load and run the plain model files."""

    def load_context(self, context):
        self.model = PDModel.load(Path(context.artifacts["files"]))

    def predict(self, context, model_input, params=None):
        return self.model.predict(model_input)


def git_state(root: Path) -> dict:
    """The commit that is checked out, and whether any file differs from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):  # git missing, or not a repository
        return {"commit": "unknown", "dirty": True}


def typical_applicant(train: pd.DataFrame, model: PDModel) -> pd.DataFrame:
    """Input example: the median or most common value of each feature, so not a real person.

    MLflow takes the expected column types from it, so whole-number columns must stay whole.
    """
    example = {}
    for f in model.features:
        if f in model.categories:
            example[f] = [str(train[f].mode()[0])]
        elif pd.api.types.is_integer_dtype(train[f]):
            example[f] = [int(train[f].median())]
        else:
            example[f] = [float(train[f].median())]
    return pd.DataFrame(example)


def connect(root: Path) -> mlflow.MlflowClient:
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow.MlflowClient()


def get_champion(client: mlflow.MlflowClient):
    """The champion's model version, or None if there is none yet."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    except MlflowException:
        return None


def log_and_register(
    root: Path,
    model: PDModel,
    example: pd.DataFrame,
    params: dict,
    metrics: dict,
    texts: dict[str, str],
    files: list[Path],
    git: dict,
) -> dict:
    """Log one run, register its model and apply the promotion rule.

    `texts` maps file names to content, `files` are existing files; both are attached to the run.
    """
    client = connect(root)
    champion = get_champion(client)
    champion_run = client.get_run(champion.run_id).data if champion else None
    metadata = {
        "model_name": MODEL_NAME,
        "git_commit": git["commit"],
        "uncommitted_changes": git["dirty"],
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "validation_metrics": {k: v for k, v in metrics.items() if k.startswith("valid_")},
    }

    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as temporary:
        mlflow.set_tags({"git_commit": git["commit"], "uncommitted_changes": git["dirty"]})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for name, text in texts.items():
            mlflow.log_text(text, name)
        for file in files:
            mlflow.log_artifact(str(file))

        model_files = Path(temporary) / "files"
        model.save(model_files, metadata)
        logged = mlflow.pyfunc.log_model(
            name="model",
            python_model=MLflowPDModel(),
            artifacts={"files": str(model_files)},
            signature=infer_signature(example, model.predict(example)),
            input_example=example,
            pip_requirements=[
                f"{p}=={installed_version(p)}" for p in ["lightgbm", "numpy", "pandas"]
            ],
            registered_model_name=MODEL_NAME,
        )
    version = str(logged.registered_model_version)

    promoted, reasons = decide_promotion(metrics, champion_run.metrics if champion_run else None)
    if champion_run and champion_run.params.get("validation_data") != params["validation_data"]:
        reasons.append(
            "WARNING: the champion was measured on different validation data, so the comparison "
            "may not be fair"
        )
    if promoted:
        model.save(root / "models" / "champion", {"version": version, **metadata})
        client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)

    runs = [v.run_id for v in client.search_model_versions(f"name='{MODEL_NAME}'")]
    best_auc = max(client.get_run(r).data.metrics[AUC_METRIC] for r in runs)
    return {
        "run_id": run.info.run_id,
        "version": version,
        "promoted": promoted,
        "reasons": reasons,
        "champion_version": version if promoted else str(champion.version),
        "best_auc": best_auc,
    }


def print_result(result: dict, auc: float) -> None:
    print(f"\nMLflow run {result['run_id']}, registered as {MODEL_NAME} version {result['version']}")
    print("PROMOTED to champion:" if result["promoted"] else "NOT promoted:")
    for reason in result["reasons"]:
        print(f"  - {reason}")
    print(f"Champion is now version {result['champion_version']}")
    # Small allowed drops can add up over many versions, so always show the distance to the best.
    print(f"Validation AUC {auc:.4f}; best of all versions {result['best_auc']:.4f}")
