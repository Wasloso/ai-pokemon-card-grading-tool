import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, FiniteFloat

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


class GeometryCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview_corners: tuple[
        tuple[FiniteFloat, FiniteFloat],
        tuple[FiniteFloat, FiniteFloat],
        tuple[FiniteFloat, FiniteFloat],
        tuple[FiniteFloat, FiniteFloat],
    ]


class CenteringCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview_lines: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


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

def _load_snapshot(settings: WebSettings, analysis_id: str):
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

    revision = session.get("active_revision")
    results = directory / "results"
    if revision is not None:
        try:
            if not isinstance(revision, str) or str(UUID(revision)) != revision:
                raise ValueError("Invalid revision")
        except ValueError as exc:
            raise HTTPException(status_code=500, detail="Stored analysis is invalid") from exc
        results = directory / "revisions" / revision / "results"

    report = _read_stored_json(results / "report.json")
    return directory, session, results, report


def _load_analysis(settings: WebSettings, analysis_id: str) -> tuple[Path, dict[str, Any]]:
    _, _, results, report = _load_snapshot(settings, analysis_id)
    return results, report


def _verified_source(directory: Path, session: dict[str, Any]) -> Path:
    from card_grader.images import MAX_BYTES

    name = session.get("source_file")
    if name not in ("source.jpg", "source.png"):
        raise HTTPException(status_code=500, detail="Stored analysis is invalid")
    source = _stored_file(directory / name)
    with source.open("rb") as file:
        data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != session.get("source_sha256"):
        raise HTTPException(status_code=409, detail="Source image has changed")
    return source


def _activate_revision(directory: Path, session: dict[str, Any], revision: str | None) -> None:
    updated = dict(session)
    if revision is None:
        updated.pop("active_revision", None)
    else:
        updated["active_revision"] = revision

    # Publish a completed revision by replacing one metadata file atomically.
    temporary = directory / f".session-{uuid4()}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(updated, file, indent=2)
        os.replace(temporary, directory / "session.json")
    finally:
        temporary.unlink(missing_ok=True)


def _new_revision(directory: Path) -> Path:
    parent = directory / "revisions"
    parent.mkdir(exist_ok=True)
    if parent.resolve(strict=True) != parent or not parent.is_dir():
        raise _not_found()
    revision = parent / str(uuid4())
    revision.mkdir(exist_ok=False)
    return revision


def _copy_artifacts(source: Path, output: Path) -> None:
    output.mkdir()
    for name in sorted(_ARTIFACT_PATHS - {"centering.png", "centering_preview.png"}):
        path = source / name
        if path.exists() or path.is_symlink():
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_stored_file(path), target)


def _correct_analysis(
    settings: WebSettings,
    analysis_id: str,
    correction: GeometryCorrection | CenteringCorrection,
) -> AnalysisResponse:
    directory, session, results, report = _load_snapshot(settings, analysis_id)
    revision = None
    completed = False
    try:
        if isinstance(correction, GeometryCorrection):
            from card_grader.analysis import analyze_card

            source = _verified_source(directory, session)
            options = session.get("options")
            if (
                not isinstance(options, dict)
                or options.get("side") not in ("front", "back")
                or options["side"] != report.get("card_side")
                or any(type(options.get(key)) is not bool for key in ("whitening", "edge_whitening", "rotate_180"))
                or options["rotate_180"] != report.get("rotation_180")
            ):
                raise HTTPException(status_code=500, detail="Stored analysis is invalid")

            revision = _new_revision(directory)
            updated = analyze_card(
                source,
                revision / "results",
                side=options["side"],
                preview_corners=correction.preview_corners,
                geometry_report=report,
                whitening_enabled=options["whitening"],
                edge_whitening=options["edge_whitening"],
            )
        else:
            from PIL import Image

            from card_grader.centering import draw_centering
            from card_grader.images import load_image
            from card_grader.manual_centering import centering_from_preview
            from card_grader.manual_geometry import CARD_HEIGHT, CARD_WIDTH

            centering = centering_from_preview(correction.preview_lines, report)
            padding = report["preview_padding"]
            rectified = load_image(_stored_file(results / "rectified.png"))
            preview = load_image(_stored_file(results / "rectified_preview.png"))
            if rectified.shape != (CARD_HEIGHT, CARD_WIDTH, 3):
                raise HTTPException(status_code=500, detail="Stored analysis is invalid")
            if preview.shape != (CARD_HEIGHT + 2 * padding, CARD_WIDTH + 2 * padding, 3):
                raise HTTPException(status_code=500, detail="Stored analysis is invalid")

            revision = _new_revision(directory)
            output = revision / "results"
            _copy_artifacts(results, output)
            Image.fromarray(draw_centering(rectified, centering)).save(output / "centering.png")
            Image.fromarray(draw_centering(preview, centering, padding=padding)).save(
                output / "centering_preview.png"
            )
            updated = dict(report, centering=centering)
            (output / "report.json").write_text(json.dumps(updated, indent=2), encoding="utf-8")

        response = AnalysisResponse(analysis_id=analysis_id, report=updated)
        _activate_revision(directory, session, revision.name)
        completed = True
        return response
    except HTTPException:
        raise
    except ValueError as exc:
        logger.info("Card correction rejected (%s): %s", analysis_id, exc)
        raise HTTPException(status_code=422, detail="Invalid card correction") from exc
    except Exception as exc:
        logger.exception("Card correction failed (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Card correction failed") from exc
    finally:
        if revision is not None and not completed:
            try:
                shutil.rmtree(revision)
            except OSError:
                logger.exception("Could not clean failed correction (%s)", analysis_id)


def _reset_analysis(settings: WebSettings, analysis_id: str) -> AnalysisResponse:
    directory, session, _, _ = _load_snapshot(settings, analysis_id)
    report = _read_stored_json(directory / "results" / "report.json")
    response = AnalysisResponse(analysis_id=analysis_id, report=report)
    try:
        _activate_revision(directory, session, None)
    except OSError as exc:
        logger.exception("Card reset failed (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Card reset failed") from exc
    return response


def create_app(settings: WebSettings | None = None) -> FastAPI:
    if settings is None:
        settings = WebSettings.from_env()

    app = FastAPI(title="Pokemon Card Grading API")
    app.state.settings = settings
    correction_lock = Lock()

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
        results, _ = _load_analysis(settings, analysis_id)
        path = _stored_file(results / artifact_path)
        return FileResponse(
            path,
            media_type="image/png",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.patch(
        "/api/analyses/{analysis_id}/geometry",
        response_model=AnalysisResponse,
        tags=["analyses"],
    )
    def correct_geometry(analysis_id: str, correction: GeometryCorrection, response: Response) -> AnalysisResponse:
        with correction_lock:
            result = _correct_analysis(settings, analysis_id, correction)
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.patch(
        "/api/analyses/{analysis_id}/centering",
        response_model=AnalysisResponse,
        tags=["analyses"],
    )
    def correct_centering(analysis_id: str, correction: CenteringCorrection, response: Response) -> AnalysisResponse:
        with correction_lock:
            result = _correct_analysis(settings, analysis_id, correction)
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.post(
        "/api/analyses/{analysis_id}/reset",
        response_model=AnalysisResponse,
        tags=["analyses"],
    )
    def reset_analysis(analysis_id: str, response: Response) -> AnalysisResponse:
        with correction_lock:
            result = _reset_analysis(settings, analysis_id)
        response.headers["Cache-Control"] = "no-store"
        return result

    return app


app = create_app()
