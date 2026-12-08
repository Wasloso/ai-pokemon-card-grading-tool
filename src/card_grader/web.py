import os
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

# Server-side configuration, independent of incoming requests
@dataclass(frozen=True)
class WebSettings:
    analysis_root: Path = Path("runs/web")

    @classmethod
    def from_env(cls) -> "WebSettings":
        root = os.environ.get(
            "CARD_GRADER_ANALYSIS_ROOT", "runs/web"
        )

        if not root.strip():
            raise ValueError(
                "CARD_GRADER_ANALYSIS_ROOT must not be empty"
            )

        return cls(
            analysis_root=Path(root).expanduser().resolve()
        )

class HealthResponse(BaseModel):
    status: str
    service: str

# Construct an independent application without loading analysis models
def create_app(settings: WebSettings | None = None) -> FastAPI:
    if settings is None:
        settings = WebSettings.from_env()

    app = FastAPI(title="Pokemon Card Grading API")
    app.state.settings = settings

    @app.get(
        "/api/health",
        response_model=HealthResponse,
        tags=["system"],
    )
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="card-grader",
        )

    return app

app = create_app()
