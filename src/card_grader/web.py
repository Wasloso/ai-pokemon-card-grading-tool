import hashlib
import json
import logging
import os
import shutil
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from pydantic import BaseModel, ConfigDict, FiniteFloat, Field

if TYPE_CHECKING:
    from card_grader.analysis import WearPredictor

logger = logging.getLogger(__name__)
CardSide = Literal["front", "back"]

# Server-side configuration, independent of incoming requests
@dataclass(frozen=True)
class WebSettings:
    analysis_root: Path = Path("runs/web")
    wear_model: Path | None = None
    wear_device: str = "auto"

    def __post_init__(self) -> None:
        if self.wear_device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("Invalid wear device")

    @classmethod
    def from_env(cls) -> "WebSettings":
        root = os.environ.get("CARD_GRADER_ANALYSIS_ROOT", "runs/web")
        if not root.strip():
            raise ValueError("CARD_GRADER_ANALYSIS_ROOT must not be empty")
        model = os.environ.get("CARD_GRADER_WEAR_MODEL")
        if model is not None and not model.strip():
            raise ValueError("CARD_GRADER_WEAR_MODEL must not be empty")
        return cls(
            analysis_root=Path(root).expanduser().resolve(),
            wear_model=Path(model).expanduser().resolve() if model else None,
            wear_device=os.environ.get("CARD_GRADER_WEAR_DEVICE", "auto"),
        )


class HealthResponse(BaseModel):
    status: str
    service: str


class CapabilitiesResponse(BaseModel):
    corner_wear: bool


def _load_wear_predictor(settings: WebSettings) -> "WearPredictor":
    from card_grader.ml.wear_inference import CornerWearPredictor

    if settings.wear_model is None:
        raise ValueError("Wear model is not configured")
    return CornerWearPredictor(settings.wear_model, device=settings.wear_device)


def _wear_options(enabled: bool, predictor: "WearPredictor | None") -> dict[str, Any]:
    if not enabled:
        return {}
    if predictor is None:
        raise HTTPException(status_code=503, detail="Corner wear model is unavailable")
    return {"predictor": predictor}


class AnalysisResponse(BaseModel):
    analysis_id: str
    report: dict[str, Any]


class PairedAnalysisResponse(BaseModel):
    analysis_id: str
    front: dict[str, Any]
    back: dict[str, Any]


class SessionSummary(BaseModel):
    analysis_id: str
    kind: Literal["single", "paired"]
    sides: list[CardSide]
    updated_at: datetime


class SessionListResponse(BaseModel):
    sessions: list[SessionSummary]
    skipped: int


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


class DamageCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(max_length=36)
    mask: str = Field(max_length=666668)


def _create_analysis(
    directory: Path,
    analysis_id: str,
    image: UploadFile,
    *,
    side: CardSide,
    whitening: bool,
    edge_whitening: bool,
    rotate_180: bool,
    corner_wear: bool = False,
    predictor: "WearPredictor | None" = None,
) -> AnalysisResponse:
    """Validate the upload, run the shared pipeline and retain successful results."""
    # Lazy imports: health checks do not need the image analysis stack
    from card_grader.analysis import analyze_card
    from card_grader.vision.geometry import CardOutlineNotFoundError
    from card_grader.vision.images import MAX_BYTES, decode_image_with_suffix

    wear_options = _wear_options(corner_wear, predictor)
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds size limit")
    if not data:
        raise HTTPException(status_code=422, detail="Empty image")
    try:
        # Validate real image contents, not the client filename or MIME type
        suffix = decode_image_with_suffix(data)[1]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    created = False
    completed = False
    try:
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=False)
        created = True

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
                **wear_options,
            )
        except CardOutlineNotFoundError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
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
        if corner_wear:
            session["options"]["corner_wear"] = True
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


def _create_paired_analysis(
    settings: WebSettings,
    front: UploadFile,
    back: UploadFile,
    *,
    whitening: bool,
    edge_whitening: bool,
    rotate_front_180: bool,
    rotate_back_180: bool,
    corner_wear: bool,
    predictor: "WearPredictor | None",
) -> PairedAnalysisResponse:
    analysis_id = str(uuid4())
    directory = _analysis_directory(settings, analysis_id)
    reports = {}
    try:
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".pair-", dir=directory.parent) as staged:
            staging = Path(staged)
            photos: tuple[tuple[CardSide, UploadFile, bool], ...] = (
                ("front", front, rotate_front_180), ("back", back, rotate_back_180)
            )
            for side, image, rotate_180 in photos:
                try:
                    result = _create_analysis(
                        staging / side, analysis_id, image, side=side,
                        whitening=whitening, edge_whitening=edge_whitening,
                        rotate_180=rotate_180, corner_wear=corner_wear, predictor=predictor,
                    )
                except HTTPException as exc:
                    raise HTTPException(
                        status_code=exc.status_code, detail=f"{side.capitalize()} photo: {exc.detail}"
                    ) from exc
                reports[side] = result.report

            response = PairedAnalysisResponse(analysis_id=analysis_id, **reports)
            os.replace(staging, directory)
        return response
    except OSError as exc:
        logger.exception("Could not save paired analysis (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Card analysis failed") from exc


_CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
_EDGES = ("top", "right", "bottom", "left")
_ARTIFACT_PATHS = frozenset(
    {
        "outline.png",
        "rectified.png",
        "rectified_preview.png",
        "rectified_clean_preview.png",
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
    | {f"whitening/{name}_automatic_mask.png" for name in _CORNERS}
    | {f"edge_whitening/{name}_automatic_mask.png" for name in _EDGES}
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

def _analysis_directory(
    settings: WebSettings, analysis_id: str, side: CardSide | None = None
) -> Path:
    try:
        if str(UUID(analysis_id)) != analysis_id:
            raise _not_found()
    except ValueError as exc:
        raise _not_found() from exc

    directory = settings.analysis_root.resolve() / analysis_id
    return directory / side if side is not None else directory


def _load_snapshot(settings: WebSettings, analysis_id: str, side: CardSide | None = None):
    directory = _analysis_directory(settings, analysis_id, side)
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
    if side is not None and report.get("card_side") != side:
        raise HTTPException(status_code=500, detail="Stored analysis is invalid")
    return directory, session, results, report


def _load_analysis(
    settings: WebSettings, analysis_id: str, side: CardSide | None = None
) -> tuple[Path, dict[str, Any]]:
    _, _, results, report = _load_snapshot(settings, analysis_id, side)
    return results, report


def _verified_source(directory: Path, session: dict[str, Any]) -> Path:
    from card_grader.vision.images import MAX_BYTES, SOURCE_FILENAMES

    name = session.get("source_file")
    if not isinstance(name, str) or name not in SOURCE_FILENAMES:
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
    *,
    side: CardSide | None = None,
    predictor: "WearPredictor | None" = None,
) -> AnalysisResponse:
    directory, session, results, report = _load_snapshot(settings, analysis_id, side)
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

            wear_enabled = options.get("corner_wear", False)
            if type(wear_enabled) is not bool:
                raise HTTPException(status_code=500, detail="Stored analysis is invalid")
            wear_options = _wear_options(wear_enabled, predictor)

            revision = _new_revision(directory)
            updated = analyze_card(
                source,
                revision / "results",
                side=options["side"],
                preview_corners=correction.preview_corners,
                geometry_report=report,
                whitening_enabled=options["whitening"],
                edge_whitening=options["edge_whitening"],
                **wear_options,
            )
        else:
            from PIL import Image

            from card_grader.vision.centering import draw_centering
            from card_grader.vision.images import load_image
            from card_grader.manual.manual_centering import centering_from_preview
            from card_grader.manual.manual_geometry import CARD_HEIGHT, CARD_WIDTH

            centering = centering_from_preview(correction.preview_lines, report)
            padding = report["preview_padding"]
            rectified = load_image(_stored_file(results / "rectified.png"))

            clean_preview = results / "rectified_clean_preview.png"

            preview_path = (
                clean_preview
                if clean_preview.exists()
                else results / "rectified_preview.png"
            )

            preview = load_image(_stored_file(preview_path))
            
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


def _damage_snapshot(settings, analysis_id, name, side):
    import numpy as np
    from PIL import Image
    from card_grader.manual.manual_damage import restore_region, section_name

    directory, session, results, report = _load_snapshot(settings, analysis_id, side)
    try:
        section = section_name(name)
        crop_path = f"{name}.png" if name in _CORNERS else f"{section}/{name}.png"
        mask_path = f"{section}/{name}_mask.png"
        with Image.open(_stored_file(results / crop_path)) as image:
            crop = np.asarray(image.convert("RGB"))
        with Image.open(_stored_file(results / mask_path)) as image:
            pixels = np.asarray(image.convert("L"))
        if not np.all((pixels == 0) | (pixels == 255)):
            raise ValueError("Invalid saved binary mask")
        mask = pixels == 255
        region = restore_region(report, name, crop, mask)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return directory, session, results, report, region, mask


def _save_damage(settings, analysis_id, name, correction, side):
    from PIL import Image
    from card_grader.manual.manual_damage import compare_components, corrected_report, section_name, unpack_mask
    from card_grader.damage.whitening import draw_whitening
    import numpy as np

    directory, session, results, report, region, old = _damage_snapshot(settings, analysis_id, name, side)
    if correction.revision != (session.get("active_revision") or "original"):
        raise HTTPException(status_code=409, detail="Analysis changed; reopen the mask editor")
    try:
        new = unpack_mask(correction.mask, old.shape)
        updated = corrected_report(report, name, region, old, new)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    revision = _new_revision(directory)
    completed = False
    try:
        output = revision / "results"
        _copy_artifacts(results, output)
        # A front report may have no centering artifacts (unsupported layout).
        # Mask corrections still apply to its measured damage regions.
        for path in ("centering.png", "centering_preview.png"):
            source = results / path
            if source.exists() or source.is_symlink():
                shutil.copyfile(_stored_file(source), output / path)
        prefix = section_name(name)
        mask_path = f"{prefix}/{name}_mask.png"
        automatic = output / f"{prefix}/{name}_automatic_mask.png"
        if not automatic.exists():
            shutil.copyfile(_stored_file(results / mask_path), automatic)
        with Image.open(_stored_file(automatic)) as image:
            pixels = np.asarray(image.convert("L"))
        if pixels.shape != new.shape or not np.isin(pixels, [0, 255]).all():
            raise ValueError("Invalid original mask")
        updated[prefix]["regions"][name]["manual_edit"]["component_comparison"] = (
            compare_components(pixels == 255, new)
        )
        Image.fromarray(new.astype(np.uint8) * 255).save(output / mask_path)
        Image.fromarray(draw_whitening(region.crop.image, new)).save(output / f"{prefix}/{name}_preview.png")
        (output / "report.json").write_text(json.dumps(updated, indent=2), encoding="utf-8")
        response = AnalysisResponse(analysis_id=analysis_id, report=updated)
        _activate_revision(directory, session, revision.name)
        completed = True
        return response
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Manual mask correction failed (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Manual mask correction failed") from exc
    finally:
        if not completed:
            shutil.rmtree(revision, ignore_errors=True)


def _reset_analysis(
    settings: WebSettings, analysis_id: str, side: CardSide | None = None
) -> AnalysisResponse:
    directory, session, _, _ = _load_snapshot(settings, analysis_id, side)
    report = _read_stored_json(directory / "results" / "report.json")
    response = AnalysisResponse(analysis_id=analysis_id, report=report)
    try:
        _activate_revision(directory, session, None)
    except OSError as exc:
        logger.exception("Card reset failed (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Card reset failed") from exc
    return response


def _session_summary(settings: WebSettings, analysis_id: str) -> SessionSummary:
    directory = _analysis_directory(settings, analysis_id)
    try:
        if directory.resolve(strict=True) != directory or not directory.is_dir():
            raise _not_found()
    except (OSError, RuntimeError) as exc:
        raise _not_found() from exc

    # Legacy single-side sessions have metadata at the root; paired sessions
    # store independent snapshots under front/ and back/.
    if (directory / "session.json").exists():
        _, _, _, report = _load_snapshot(settings, analysis_id)
        side = report.get("card_side")
        if side not in ("front", "back"):
            raise HTTPException(status_code=500, detail="Stored analysis is invalid")
        return SessionSummary(
            analysis_id=analysis_id, kind="single", sides=[side],
            updated_at=datetime.fromtimestamp(
                _stored_file(directory / "session.json").stat().st_mtime, timezone.utc
            ),
        )

    sides: tuple[CardSide, CardSide] = ("front", "back")
    timestamps = []
    for side in sides:
        side_directory, _, _, _ = _load_snapshot(settings, analysis_id, side)
        timestamps.append(_stored_file(side_directory / "session.json").stat().st_mtime)
    return SessionSummary(
        analysis_id=analysis_id, kind="paired", sides=list(sides),
        updated_at=datetime.fromtimestamp(max(timestamps), timezone.utc),
    )


def _list_sessions(settings: WebSettings) -> SessionListResponse:
    root = settings.analysis_root.resolve()
    if not root.exists():
        return SessionListResponse(sessions=[], skipped=0)

    sessions = []
    skipped = 0
    for directory in root.iterdir():
        try:
            if str(UUID(directory.name)) != directory.name:
                continue
        except ValueError:
            continue  # Ignore temporary staging directories and unrelated files.
        try:
            sessions.append(_session_summary(settings, directory.name))
        except (HTTPException, OSError, ValueError, RuntimeError):
            skipped += 1
    sessions.sort(key=lambda item: (item.updated_at, item.analysis_id), reverse=True)
    return SessionListResponse(sessions=sessions, skipped=skipped)


def _delete_analysis(settings: WebSettings, analysis_id: str) -> None:
    # Validate the entire session before deleting its root, including both sides.
    _session_summary(settings, analysis_id)
    directory = _analysis_directory(settings, analysis_id)
    try:
        shutil.rmtree(directory)
    except OSError as exc:
        logger.exception("Card deletion failed (%s)", analysis_id)
        raise HTTPException(status_code=500, detail="Card deletion failed") from exc


def create_app(settings: WebSettings | None = None) -> FastAPI:
    if settings is None:
        settings = WebSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.wear_model is not None:
            app.state.wear_predictor = _load_wear_predictor(settings)
        try:
            yield
        finally:
            app.state.wear_predictor = None

    app = FastAPI(title="Pokemon Card Grading API", lifespan=lifespan)
    app.state.settings = settings
    app.state.wear_predictor = None
    # Serialize analysis, correction and deletion in this local single-worker API.
    correction_lock = Lock()

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service="card-grader")

    @app.get("/api/capabilities", response_model=CapabilitiesResponse, tags=["system"])
    def capabilities() -> CapabilitiesResponse:
        return CapabilitiesResponse(corner_wear=app.state.wear_predictor is not None)

    @app.post(
        "/api/analyses",
        response_model=AnalysisResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["analyses"],
    )
    def create_analysis(
        image: Annotated[UploadFile, File()],
        side: Annotated[CardSide, Form()],
        whitening: Annotated[bool, Form()] = True,
        edge_whitening: Annotated[bool, Form()] = True,
        rotate_180: Annotated[bool, Form()] = False,
        corner_wear: Annotated[bool, Form()] = False,
    ) -> AnalysisResponse:
        with correction_lock:
            analysis_id = str(uuid4())
            return _create_analysis(
                _analysis_directory(settings, analysis_id),
                analysis_id,
                image,
                side=side,
                whitening=whitening,
                edge_whitening=edge_whitening,
                rotate_180=rotate_180,
                corner_wear=corner_wear,
                predictor=app.state.wear_predictor,
            )

    @app.post(
        "/api/paired-analyses",
        response_model=PairedAnalysisResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["analyses"],
    )
    def create_paired_analysis(
        front: Annotated[UploadFile, File()],
        back: Annotated[UploadFile, File()],
        whitening: Annotated[bool, Form()] = True,
        edge_whitening: Annotated[bool, Form()] = True,
        rotate_front_180: Annotated[bool, Form()] = False,
        rotate_back_180: Annotated[bool, Form()] = False,
        corner_wear: Annotated[bool, Form()] = False,
    ) -> PairedAnalysisResponse:
        with correction_lock:
            return _create_paired_analysis(
                settings, front, back, whitening=whitening, edge_whitening=edge_whitening,
                rotate_front_180=rotate_front_180, rotate_back_180=rotate_back_180,
                corner_wear=corner_wear, predictor=app.state.wear_predictor,
            )

    @app.get("/api/analyses", response_model=SessionListResponse, tags=["analyses"])
    def list_analyses(response: Response) -> SessionListResponse:
        with correction_lock:
            result = _list_sessions(settings)
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.get(
        "/api/paired-analyses/{analysis_id}",
        response_model=PairedAnalysisResponse,
        tags=["analyses"],
    )
    def get_paired_analysis(analysis_id: str, response: Response) -> PairedAnalysisResponse:
        with correction_lock:
            _, front = _load_analysis(settings, analysis_id, "front")
            _, back = _load_analysis(settings, analysis_id, "back")
        response.headers["Cache-Control"] = "no-store"
        return PairedAnalysisResponse(analysis_id=analysis_id, front=front, back=back)

    @app.get(
        "/api/analyses/{analysis_id}",
        response_model=AnalysisResponse,
        tags=["analyses"],
    )
    def get_analysis(analysis_id: str, response: Response, side: CardSide | None = None) -> AnalysisResponse:
        with correction_lock:
            _, report = _load_analysis(settings, analysis_id, side)
        response.headers["Cache-Control"] = "no-store"
        return AnalysisResponse(analysis_id=analysis_id, report=report)

    @app.get("/api/analyses/{analysis_id}/grades", tags=["analyses"])
    def get_grades(analysis_id: str, response: Response) -> dict[str, Any]:
        from card_grader.grading.grading_engine import estimate_grades

        # Read both current revisions atomically with respect to corrections.
        with correction_lock:
            summary = _session_summary(settings, analysis_id)
            if summary.kind == "paired":
                reports = [_load_analysis(settings, analysis_id, side)[1]
                           for side in ("front", "back")]
            else:
                reports = [_load_analysis(settings, analysis_id)[1]]
            try:
                grades = estimate_grades(*reports)
                if len(reports) == 2:
                    from card_grader.grading.bgs_preview import paired_preview
                    comparison = paired_preview(reports, grades)
                    if comparison is not None:
                        grades["bgs_preview"] = comparison
            except ValueError as exc:
                logger.exception("Could not estimate grades (%s)", analysis_id)
                raise HTTPException(status_code=500, detail="Stored analysis is invalid") from exc
        response.headers["Cache-Control"] = "no-store"
        return {"analysis_id": analysis_id, "grades": grades}

    @app.get(
        "/api/analyses/{analysis_id}/artifacts/{artifact_path:path}",
        response_class=Response,
        responses={200: {"content": {"image/png": {}}}},
        tags=["analyses"],
    )
    def get_artifact(analysis_id: str, artifact_path: str, side: CardSide | None = None) -> Response:
        if artifact_path not in _ARTIFACT_PATHS:
            raise _not_found()
        with correction_lock:
            results, _ = _load_analysis(settings, analysis_id, side)
            path = _stored_file(results / artifact_path)
            # Read before releasing the lock so deletion cannot invalidate the response.
            content = path.read_bytes()
        return Response(
            content,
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
    def correct_geometry(
        analysis_id: str, correction: GeometryCorrection, response: Response, side: CardSide | None = None
    ) -> AnalysisResponse:
        with correction_lock:
            result = _correct_analysis(
                settings, analysis_id, correction, side=side, predictor=app.state.wear_predictor
            )
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.patch(
        "/api/analyses/{analysis_id}/centering",
        response_model=AnalysisResponse,
        tags=["analyses"],
    )
    def correct_centering(
        analysis_id: str, correction: CenteringCorrection, response: Response, side: CardSide | None = None
    ) -> AnalysisResponse:
        with correction_lock:
            result = _correct_analysis(settings, analysis_id, correction, side=side)
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.get("/api/analyses/{analysis_id}/damage/{region}", tags=["analyses"])
    def get_damage_editor(analysis_id: str, region: str, response: Response, side: CardSide | None = None):
        import numpy as np
        from PIL import Image
        from card_grader.manual.manual_damage import pack_mask, section_name
        with correction_lock:
            _, session, results, _, damage, mask = _damage_snapshot(settings, analysis_id, region, side)
            result = dict(revision=session.get("active_revision") or "original", width=mask.shape[1],
                          height=mask.shape[0], mask=pack_mask(mask), allowed=pack_mask(damage.analysis_mask))
            automatic = results / f"{section_name(region)}/{region}_automatic_mask.png"
            if automatic.exists() or automatic.is_symlink():
                with Image.open(_stored_file(automatic)) as image:
                    pixels = np.asarray(image.convert("L"))
                if (pixels.shape != mask.shape or not np.all((pixels == 0) | (pixels == 255))
                        or np.any((pixels == 255) & ~damage.analysis_mask)):
                    raise HTTPException(status_code=500, detail="Stored automatic mask is invalid")
                result["automatic"] = pack_mask(pixels == 255)
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.patch("/api/analyses/{analysis_id}/damage/{region}", response_model=AnalysisResponse, tags=["analyses"])
    def correct_damage(analysis_id: str, region: str, correction: DamageCorrection, response: Response,
                       side: CardSide | None = None):
        with correction_lock:
            result = _save_damage(settings, analysis_id, region, correction, side)
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.post(
        "/api/analyses/{analysis_id}/reset",
        response_model=AnalysisResponse,
        tags=["analyses"],
    )
    def reset_analysis(analysis_id: str, response: Response, side: CardSide | None = None) -> AnalysisResponse:
        with correction_lock:
            result = _reset_analysis(settings, analysis_id, side)
        response.headers["Cache-Control"] = "no-store"
        return result

    @app.delete(
        "/api/analyses/{analysis_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        response_class=Response,
        tags=["analyses"],
    )
    def delete_analysis(analysis_id: str) -> Response:
        with correction_lock:
            _delete_analysis(settings, analysis_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()
