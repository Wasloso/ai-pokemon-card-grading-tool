import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Server-side configuration, independent of incoming requests
@dataclass(frozen=True)
class WebSettings:
    analysis_root: Path = Path("runs/web")

    @classmethod
    def from_env(cls) -> "WebSettings":
        root = os.environ.get("CARD_GRADER_ANALYSIS_ROOT", "runs/web")
        if not root.strip():
            raise ValueError("CARD_GRADER_ANALYSIS_ROOT must not be empty")
        return cls(analysis_root=Path(root).expanduser().resolve())


class HealthResponse(BaseModel):
    status: str
    service: str


class AnalysisResponse(BaseModel):
    analysis_id: str
    report: dict[str, Any]

def _create_analysis(
    settings: WebSettings,
    image: UploadFile,
    *,
    side: str,
    whitening: bool,
    edge_whitening: bool,
    rotate_180: bool,
) -> AnalysisResponse:
    """Validate the upload, run the shared pipeline and retain successful results."""
    # Lazy imports: health checks do not need the image analysis stack
    from card_grader.analysis import analyze_card
    from card_grader.images import MAX_BYTES, decode_image

    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds size limit")
    if not data:
        raise HTTPException(status_code=422, detail="Empty image")
    try:
        # Validate real image contents, not the client filename or MIME type
        decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    analysis_id = str(uuid4())
    directory = settings.analysis_root / analysis_id
    created = False
    completed = False
    try:
        settings.analysis_root.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=False)
        created = True

        suffix = ".png" if data.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"
        source = directory / f"source{suffix}"
        source.write_bytes(data)

        try:
            report = analyze_card(
                source,
                directory / "results",
                side=side,
                whitening_enabled=whitening,
                edge_whitening=edge_whitening,
                rotate_180=rotate_180,
            )
        except ValueError as exc:
            logger.info("Card analysis rejected (%s): %s", analysis_id, exc)
            raise HTTPException(
                status_code=422, detail="Could not analyze the card image"
            ) from exc

        session = {
            "analysis_id": analysis_id,
            "source_file": source.name,
            "source_sha256": hashlib.sha256(data).hexdigest(),
            "options": {
                "side": side,
                "whitening": whitening,
                "edge_whitening": edge_whitening,
                "rotate_180": rotate_180,
            },
        }
        (directory / "session.json").write_text(
            json.dumps(session, indent=2), encoding="utf-8"
        )
        response = AnalysisResponse(analysis_id=analysis_id, report=report)
        completed = True
        return response
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Card analysis failed (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Card analysis failed") from exc
    finally:
        if created and not completed:
            try:
                shutil.rmtree(directory)
            except OSError:
                logger.exception("Could not clean failed analysis (%s)", analysis_id)


_CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
_EDGES = ("top", "right", "bottom", "left")
_ARTIFACT_PATHS = frozenset(
    {
        "outline.png",
        "rectified.png",
        "rectified_preview.png",
        "centering.png",
        "centering_preview.png",
    }
    | {f"{name}.png" for name in _CORNERS}
    | {
        f"whitening/{name}_{kind}.png"
        for name in _CORNERS
        for kind in ("mask", "preview")
    }
    | {
        f"edge_whitening/{name}{suffix}.png"
        for name in _EDGES
        for suffix in ("", "_mask", "_preview")
    }
    | {
        f"damage_masks/{name}_{kind}.png"
        for name in _CORNERS
        for kind in ("roi", "card", "analysis", "reference", "boundary")
    }
)


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Analysis or artifact not found")

def _stored_file(path: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
        if resolved != path or not resolved.is_file():
            raise _not_found()
    except (OSError, RuntimeError, ValueError) as exc:
        raise _not_found() from exc
    return resolved

def _read_stored_json(path: Path) -> dict[str, Any]:
    path = _stored_file(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return value
    except (OSError, ValueError) as exc:
        logger.exception("Could not read stored analysis metadata")
        raise HTTPException(status_code=500, detail="Stored analysis is invalid") from exc

def _load_analysis(settings: WebSettings, analysis_id: str) -> tuple[Path, dict[str, Any]]:
    try:
        if str(UUID(analysis_id)) != analysis_id:
            raise _not_found()
    except ValueError as exc:
        raise _not_found() from exc

    directory = settings.analysis_root.resolve() / analysis_id
    session = _read_stored_json(directory / "session.json")
    if session.get("analysis_id") != analysis_id:
        logger.error("Stored analysis identifier mismatch (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Stored analysis is invalid")
    report = _read_stored_json(directory / "results" / "report.json")
    return directory, report

def create_app(settings: WebSettings | None = None) -> FastAPI:
    if settings is None:
        settings = WebSettings.from_env()

    app = FastAPI(title="Pokemon Card Grading API")
    app.state.settings = settings

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service="card-grader")

    @app.post(
        "/api/analyses",
        response_model=AnalysisResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["analyses"],
    )
    def create_analysis(
        image: Annotated[UploadFile, File()],
        side: Annotated[Literal["front", "back"], Form()],
        whitening: Annotated[bool, Form()] = True,
        edge_whitening: Annotated[bool, Form()] = True,
        rotate_180: Annotated[bool, Form()] = False,
    ) -> AnalysisResponse:
        return _create_analysis(
            settings,
            image,
            side=side,
            whitening=whitening,
            edge_whitening=edge_whitening,
            rotate_180=rotate_180,
        )

    @app.get(
        "/api/analyses/{analysis_id}",
        response_model=AnalysisResponse,
        tags=["analyses"],
    )
    def get_analysis(analysis_id: str, response: Response) -> AnalysisResponse:
        _, report = _load_analysis(settings, analysis_id)
        response.headers["Cache-Control"] = "no-store"
        return AnalysisResponse(analysis_id=analysis_id, report=report)

    @app.get(
        "/api/analyses/{analysis_id}/artifacts/{artifact_path:path}",
        response_class=FileResponse,
        responses={200: {"content": {"image/png": {}}}},
        tags=["analyses"],
    )
    def get_artifact(analysis_id: str, artifact_path: str) -> FileResponse:
        if artifact_path not in _ARTIFACT_PATHS:
            raise _not_found()
        directory, _ = _load_analysis(settings, analysis_id)
        path = _stored_file(directory / "results" / artifact_path)
        return FileResponse(
            path,
            media_type="image/png",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    return app


app = create_app()
