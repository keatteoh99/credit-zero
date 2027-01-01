"""The PD model as plain files, and the rule for when a new model becomes champion.

Nothing here needs MLflow, so the scoring API can load models/champion/ without it.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

AUC_TOLERANCE = 0.002
GAP_TOLERANCE = 0.002  # 0.2 percentage points
ROUNDING = 1e-9  # so that "exactly on the limit" is not decided by floating-point noise

AUC_METRIC = "valid_auc_overall"
GAP_METRIC = "valid_calibration_gap_thin_file"

# The policy simulator adds the decision cutoffs to the champion folder under this name.
POLICY_FILE = "policy.json"


@dataclass
class PDModel:
    """LightGBM plus its calibration: applicant features in, probability of default out."""

    booster: lgb.Booster
    calibration_raw: list[float]  # raw scores, increasing
    calibration_pd: list[float]  # the calibrated PD at each raw score
    features: list[str]
    categories: dict[str, list[str]]  # text features and the values seen in training
    ranges: dict[str, list[float]]  # number features and their [lowest, highest] in training

    @classmethod
    def from_training(cls, booster, calibrator, train: pd.DataFrame) -> "PDModel":
        """`train` holds its text features as pandas categories; `calibrator` is isotonic."""
        features = booster.feature_name()
        texts = [f for f in features if isinstance(train[f].dtype, pd.CategoricalDtype)]
        return cls(
            booster=booster,
            calibration_raw=calibrator.X_thresholds_.tolist(),
            calibration_pd=calibrator.y_thresholds_.tolist(),
            features=features,
            categories={f: train[f].cat.categories.tolist() for f in texts},
            ranges={
                f: [float(train[f].min()), float(train[f].max())]
                for f in features
                if f not in texts
            },
        )

    def prepare(self, applicants: pd.DataFrame) -> pd.DataFrame:
        """Columns as LightGBM expects them. A category not seen in training becomes missing."""
        x = {}
        for f in self.features:
            if f in self.categories:
                known = applicants[f].isin(self.categories[f])
                x[f] = pd.Categorical(applicants[f].where(known), categories=self.categories[f])
            else:
                x[f] = applicants[f].to_numpy(dtype=float)
        return pd.DataFrame(x)

    def raw_score(self, applicants: pd.DataFrame) -> np.ndarray:
        """LightGBM's own score, before calibration."""
        return self.booster.predict(self.prepare(applicants))

    def contributions(self, applicants: pd.DataFrame) -> pd.DataFrame:
        """SHAP values, computed by LightGBM: how far each feature moved the score."""
        values = self.booster.predict(self.prepare(applicants), pred_contrib=True)
        return pd.DataFrame(values[:, :-1], columns=self.features)  # the last column is the base

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        """Isotonic calibration is a line through known points, flat beyond both ends."""
        return np.interp(raw, self.calibration_raw, self.calibration_pd)

    def predict(self, applicants: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default (PD) per applicant."""
        return self.calibrate(self.raw_score(applicants))

    def save(self, folder: Path, metadata: dict) -> None:
        """Replace `folder` only once every file is written, so it is never half-finished."""
        temporary = folder.with_name(folder.name + "_new")
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        self.booster.save_model(temporary / "model.txt")
        write_json(
            temporary / "calibration.json",
            {"raw": self.calibration_raw, "pd": self.calibration_pd},
        )
        write_json(
            temporary / "features.json",
            {
                "features": self.features,
                "categories": self.categories,
                "ranges": self.ranges,
            },
        )
        write_json(temporary / "metadata.json", metadata)
        if folder.exists():
            shutil.rmtree(folder)
        temporary.rename(folder)

    @classmethod
    def load(cls, folder: Path) -> "PDModel":
        calibration = read_json(folder / "calibration.json")
        columns = read_json(folder / "features.json")
        return cls(
            booster=lgb.Booster(model_file=folder / "model.txt"),
            calibration_raw=calibration["raw"],
            calibration_pd=calibration["pd"],
            features=columns["features"],
            categories=columns["categories"],
            ranges=columns["ranges"],
        )

    @staticmethod
    def metadata(folder: Path) -> dict:
        return read_json(folder / "metadata.json")


def model_label(metadata: dict) -> dict:
    """What the reports and the demo page say about the model behind them."""
    return {
        "name": metadata["model_name"],
        "version": metadata["version"],
        "commit": metadata["git_commit"],
        "trained": metadata["date"][:10],
    }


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


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=1), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def decide_promotion(new: dict, champion: dict | None) -> tuple[bool, list[str]]:
    """Should the new version become champion? Returns the answer and the reason for each check.

    Only validation metrics count: using the test set here would make its results optimistic.
    """
    if champion is None:
        return True, ["there is no champion yet"]

    auc, old_auc = new[AUC_METRIC], champion[AUC_METRIC]
    gap, old_gap = new[GAP_METRIC], champion[GAP_METRIC]
    auc_ok = auc >= old_auc - AUC_TOLERANCE - ROUNDING
    gap_ok = gap <= old_gap + GAP_TOLERANCE + ROUNDING
    auc_reason = (
        f"{'OK' if auc_ok else 'FAILED'}: validation AUC {auc:.4f} against {old_auc:.4f} "
        f"(may be at most {AUC_TOLERANCE} lower)"
    )
    gap_reason = (
        f"{'OK' if gap_ok else 'FAILED'}: thin-file calibration gap {gap:.2%} against "
        f"{old_gap:.2%} (may be at most {GAP_TOLERANCE * 100:.1f} points larger)"
    )
    return auc_ok and gap_ok, [auc_reason, gap_reason]
