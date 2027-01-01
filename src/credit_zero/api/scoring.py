"""From applicant features to a lending decision, using only the files in models/champion/."""

from pathlib import Path

import pandas as pd

from credit_zero.api.reasons import input_problems, top_reasons
from credit_zero.api.schemas import Applicant
from credit_zero.models.champion import POLICY_FILE, PDModel, read_json


class Scorer:
    def __init__(self, folder: Path):
        """Load the champion, and refuse to start if it does not fit this code."""
        self.model = PDModel.load(folder)
        self.metadata = PDModel.metadata(folder)
        self.policy = read_json(folder / POLICY_FILE)
        self.version = f"{self.metadata['model_name']} v{self.metadata['version']}"

        if set(self.model.features) != set(Applicant.model_fields):
            raise ValueError("The API fields do not match the champion's features")
        if self.policy["model_version"] != self.metadata["version"]:
            raise ValueError("The policy cutoffs belong to another model. Run the pipeline again")

    def score(self, applicants: list[dict]) -> list[dict]:
        """One decision per applicant, in the same order."""
        problems = [
            input_problems(a, self.model.categories, self.model.ranges) for a in applicants
        ]
        usable = [a for a, found in zip(applicants, problems, strict=True) if not found]
        scored = iter(self._score_usable(usable) if usable else [])
        return [
            {
                "pd": None,
                "decision": "refer",
                "suggested_limit": None,  # a person decides
                "reasons": found,
                "model_version": self.version,
            }
            if found
            else next(scored)
            for found in problems
        ]

    def _score_usable(self, applicants: list[dict]) -> list[dict]:
        table = pd.DataFrame(applicants)
        pds = self.model.predict(table)
        contributions = self.model.contributions(table).to_dict("records")
        return [
            self._decide(a, float(p), c)
            for a, p, c in zip(applicants, pds, contributions, strict=True)
        ]

    def _decide(self, applicant: dict, pd_hat: float, contributions: dict) -> dict:
        """The inclusive referral policy: full loan, smaller loan for referrals, or no loan."""
        if pd_hat < self.policy["approve_below"]:
            decision, share = "approve", 1.0
        elif pd_hat < self.policy["decline_from"]:
            decision, share = "refer", self.policy["refer_share"]
        else:
            decision, share = "decline", 0.0
        return {
            "pd": pd_hat,
            "decision": decision,
            "suggested_limit": round(applicant["AMT_CREDIT"] * share, 2),
            "reasons": top_reasons(applicant, contributions, raising=decision != "approve"),
            "model_version": self.version,
        }
