import threading
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse

from detection.face.face_database import FaceDatabase
from detection.face.face_recognition_engine import FaceRecognizer
from utils.image_utils import read_image_from_bytes
from config.settings import settings
from utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/face", tags=["Face Recognition"])

_db: FaceDatabase | None = None
_recognizer: FaceRecognizer | None = None
_lock = threading.Lock()


def _get_db() -> FaceDatabase:
    global _db
    if _db is None:
        with _lock:
            if _db is None:
                _db = FaceDatabase(settings.paths.faces_dir)
                _db.load()
    return _db


def _get_recognizer() -> FaceRecognizer:
    global _recognizer
    if _recognizer is None:
        with _lock:
            if _recognizer is None:
                _recognizer = FaceRecognizer(
                    db=_get_db(),
                    tolerance=settings.face.tolerance,
                    model=settings.face.model,
                    upsample=settings.face.upsample,
                    unknown_label=settings.face.unknown_label,
                )
    return _recognizer


def _reset():
    global _db, _recognizer
    with _lock:
        _db = None
        _recognizer = None


@router.post("/recognize", summary="Recognize faces in an image against the registered database")
async def recognize_faces(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Image file required.")
    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")
    try:
        data = await file.read()
        img = read_image_from_bytes(data)
        recognizer = _get_recognizer()
        results_raw = recognizer.recognize(img)
        results = [
            {
                "name": r.name,
                "confidence": r.confidence,
                "is_known": r.is_known,
                "box": {
                    "x1": r.detection.left, "y1": r.detection.top,
                    "x2": r.detection.right, "y2": r.detection.bottom,
                },
            }
            for r in results_raw
        ]
        log.info(f"Face recognition: {len(results)} face(s) in {file.filename}")
        return JSONResponse({"count": len(results), "faces": results})
    except Exception as e:
        log.error(f"Face recognition error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/register", summary="Register a new face into the database")
async def register_face(
    name: str = Form(...),
    file: UploadFile = File(...),
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Image file required.")
    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")
    try:
        data = await file.read()
        db = _get_db()
        success, msg = db.add_face_from_bytes(name, data, file.filename)
        if not success:
            raise HTTPException(status_code=422, detail=msg)
        _reset()
        log.info(f"Registered face via API: {name}")
        return JSONResponse({"status": "registered", "name": name.strip().title(), "message": msg})
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Register face error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/remove/{name}", summary="Remove a registered face by display name")
async def remove_face(name: str):
    try:
        db = _get_db()
        success, msg = db.remove_face(name)
        if not success:
            raise HTTPException(status_code=404, detail=msg)
        _reset()
        return JSONResponse({"status": "removed", "name": name, "message": msg})
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Remove face error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/list", summary="List all registered face names")
async def list_faces():
    db = _get_db()
    stats = db.stats()
    return JSONResponse({"total": stats["total"], "names": stats["names"]})


@router.post("/reload", summary="Force reload the face database from disk")
async def reload_db():
    _reset()
    db = _get_db()
    return JSONResponse({"status": "reloaded", "total": db.stats()["total"]})
