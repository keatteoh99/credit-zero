"""The web layer of the scoring API. It has no authentication: local demo only.

    uv run uvicorn --factory credit_zero.api.app:create_app      then open /docs
"""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from credit_zero.api.schemas import Applicant, Batch, BatchDecisions, Decision, Health
from credit_zero.api.scoring import Scorer
from credit_zero.paths import Paths


def create_app(champion: Path | None = None) -> FastAPI:
    scorer = Scorer(champion or Paths().champion)  # fails here if the champion is incomplete
    app = FastAPI(
        title="CREDIT-ZERO scoring API",
        description="Local demo only: no authentication. Amounts are in currency units.",
    )

    @app.exception_handler(RequestValidationError)
    def invalid_input(request: Request, error: RequestValidationError) -> JSONResponse:
        """Say what is wrong and where, without repeating the applicant's data."""
        details = [{"field": list(e["loc"]), "problem": e["msg"]} for e in error.errors()]
        return JSONResponse({"detail": details}, status_code=422)

    @app.get("/health")
    def health() -> Health:
        return Health(
            status="ok",
            model_version=scorer.version,
            model_commit=scorer.metadata["git_commit"],
        )

    @app.post("/score")
    def score(applicant: Applicant) -> Decision:
        return scorer.score([applicant.model_dump()])[0]

    @app.post("/score/batch")
    def score_batch(batch: Batch) -> BatchDecisions:
        return {"results": scorer.score([a.model_dump() for a in batch.applicants])}

    return app
