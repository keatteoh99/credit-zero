"""Record a training run in MLflow, register the model, and promote it if it earns it.

This is the only module that imports MLflow (a development dependency).
Everything is stored locally: mlflow.db holds the records and mlruns/ holds the files.
"""

import hashlib
import json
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

from credit_zero.models.champion import (
    AUC_METRIC,
    PDModel,
    decide_promotion,
    model_label,
    write_json,
)
from credit_zero.models.training import TrainingRun
from credit_zero.paths import Paths

EXPERIMENT = "credit-zero"
MODEL_NAME = "credit-zero-pd"
CHAMPION = "champion"


class MLflowPDModel(mlflow.pyfunc.PythonModel):
    """Lets MLflow load and run the plain model files."""

    def load_context(self, context):
        self.model = PDModel.load(Path(context.artifacts["files"]))

    def predict(self, context, model_input, params=None):
        return self.model.predict(model_input)


# The code that decides what a trained model looks like. Later commits to other files (README,
# demo, policy) do not make a model different.
MODEL_CODE = [
    "src/credit_zero/data",
    "src/credit_zero/features",
    "src/credit_zero/models",
    "uv.lock",
]


def git_state(root: Path) -> dict:
    """commit: what is checked out. dirty: whether any file differs from it.
    model_code: the last commit that changed MODEL_CODE, or None if that code has unsaved changes.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        code_changed = git("status", "--porcelain", "--", *MODEL_CODE)
        code_commit = git("log", "-1", "--format=%H", "--", *MODEL_CODE)
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
            "model_code": None if code_changed else code_commit or None,
        }
    except (OSError, subprocess.CalledProcessError):  # git missing, or not a repository
        return {"commit": "unknown", "dirty": True, "model_code": None}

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


def difference_from_champion(fingerprint: dict, champion, folder: Path) -> str | None:
    """Why this run is not simply a repeat of the champion, or None if it is one."""
    if champion is None:
        return "there is no champion yet"
    if not (folder / "metadata.json").exists():
        return "models/champion/ is missing"
    exported = PDModel.metadata(folder)
    if exported["version"] != str(champion.version) or "fingerprint" not in exported:
        return "the exported champion has no matching fingerprint"
    if fingerprint["model_code"] is None:
        return "the model code has uncommitted changes, so a repeat cannot be proven"
    names = {"data": "data", "model_code": "model code", "settings": "training settings"}
    changed = [names[k] for k in names if fingerprint[k] != exported["fingerprint"][k]]
    return f"changed since the champion: {', '.join(changed)}" if changed else None


def register_run(paths: Paths, run: TrainingRun, git: dict) -> dict:
    """Log the run in MLflow. Unless it repeats the champion, register it and apply the rule.

    On promotion, also export the model and publish its results to reports/model_results.json.
    The outcome is saved in models/last_run.json.
    """
    client = connect(paths.root)
    champion = get_champion(client)
    champion_run = client.get_run(champion.run_id).data if champion else None
    settings = json.dumps(run.settings, sort_keys=True).encode()
    fingerprint = {
        "data": run.data_hash,
        "model_code": git["model_code"],
        "settings": hashlib.sha256(settings).hexdigest()[:12],
    }
    difference = difference_from_champion(fingerprint, champion, paths.champion)
    metadata = {
        "model_name": MODEL_NAME,
        "git_commit": git["commit"],
        "uncommitted_changes": git["dirty"],
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "fingerprint": fingerprint,
        "validation_data": run.params["validation_data"],
        "validation_metrics": {k: v for k, v in run.metrics.items() if k.startswith("valid_")},
    }

    with mlflow.start_run() as mlflow_run, tempfile.TemporaryDirectory() as temporary:
        mlflow.set_tags(
            {
                "git_commit": git["commit"],
                "uncommitted_changes": git["dirty"],
                **{f"fingerprint_{k}": v for k, v in fingerprint.items()},
            }
        )
        if difference is None:
            mlflow.set_tag("repeats_champion_version", champion.version)
        mlflow.log_params(run.params)
        mlflow.log_metrics(run.metrics)
        log_files(paths, run)
        if difference is not None:
            model_files = Path(temporary) / "files"
            run.model.save(model_files, metadata)
            logged = mlflow.pyfunc.log_model(
                name="model",
                python_model=MLflowPDModel(),
                artifacts={"files": str(model_files)},
                signature=infer_signature(run.example, run.model.predict(run.example)),
                input_example=run.example,
                pip_requirements=[
                    f"{p}=={installed_version(p)}" for p in ["lightgbm", "numpy", "pandas"]
                ],
                registered_model_name=MODEL_NAME,
            )

    if difference is None:
        version, promoted = None, False
        reasons = ["same data, model code and settings as the champion, so no new version"]
    else:
        version = str(logged.registered_model_version)
        promoted, reasons = decide_promotion(
            run.metrics, champion_run.metrics if champion_run else None
        )
        if champion_run and champion_run.params.get("validation_data") != metadata["validation_data"]:
            reasons.append(
                "WARNING: the champion was measured on different validation data, so the "
                "comparison may not be fair"
            )
    if promoted:
        metadata = {"version": version, **metadata}
        run.model.save(paths.champion, metadata)
        paths.reports.mkdir(exist_ok=True)
        write_json(paths.model_results, {"model": model_label(metadata), **run.results})
        client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)

    runs = [v.run_id for v in client.search_model_versions(f"name='{MODEL_NAME}'")]
    best_auc = max(client.get_run(r).data.metrics[AUC_METRIC] for r in runs)
    result = {
        "run_id": mlflow_run.info.run_id,
        "version": version,
        "difference": difference,
        "promoted": promoted,
        "reasons": reasons,
        "champion_version": version if promoted else str(champion.version),
        "auc": run.metrics[AUC_METRIC],
        "best_auc": best_auc,
    }
    write_json(paths.last_run, result)
    return result


def log_files(paths: Paths, run: TrainingRun) -> None:
    bins = {s: pd.DataFrame(rows) for s, rows in run.results["calibration_bins"].items()}
    mlflow.log_text(pd.concat(bins, names=["segment", "bin"]).to_csv(), "calibration_table.csv")
    mlflow.log_text(
        pd.DataFrame(run.results["top_features"]).to_csv(index=False), "top_features.csv"
    )
    mlflow.log_dict(run.results, "model_results.json")
    model_card = paths.root / "docs" / "model_card.md"
    if model_card.exists():
        mlflow.log_artifact(str(model_card))


def outcome(result: dict) -> str:
    """One line for the pipeline summary."""
    kept = f"champion stays v{result['champion_version']}"
    if result["promoted"]:
        return f"v{result['version']} PROMOTED to champion ({result['difference']})"
    if result["version"] is None:
        return f"identical to the champion (same data, model code and settings); {kept}"
    return f"v{result['version']} trained but NOT PROMOTED; {kept}"


def print_result(result: dict) -> None:
    print(f"\nMLflow run {result['run_id']}: {outcome(result)}")
    for reason in result["reasons"]:
        print(f"  - {reason}")
    # Small allowed drops can add up over many versions, so always show the distance to the best.
    print(f"Validation AUC {result['auc']:.4f}; best of all versions {result['best_auc']:.4f}")
