import threading
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from ocr.persian.persian_ocr import PersianOCR
from ocr.license_plate.plate_ocr import PlateOCR
from utils.image_utils import read_image_from_bytes
from config.settings import settings
from utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/ocr", tags=["OCR"])

_persian_ocr: PersianOCR | None = None
_plate_ocr: PlateOCR | None = None
_persian_lock = threading.Lock()
_plate_lock = threading.Lock()


def get_persian_ocr() -> PersianOCR:
    global _persian_ocr
    if _persian_ocr is None:
        with _persian_lock:
            if _persian_ocr is None:
                _persian_ocr = PersianOCR(
                    languages=settings.ocr.languages,
                    gpu=settings.ocr.gpu,
                    paragraph=settings.ocr.paragraph,
                )
    return _persian_ocr


def get_plate_ocr() -> PlateOCR:
    global _plate_ocr
    if _plate_ocr is None:
        with _plate_lock:
            if _plate_ocr is None:
                _plate_ocr = PlateOCR(
                    languages=settings.plate.languages,
                    gpu=settings.ocr.gpu,
                )
    return _plate_ocr


@router.post("/persian", summary="Extract Persian and English text from an image")
async def persian_ocr(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Image file required.")
    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")
    try:
        data = await file.read()
        img = read_image_from_bytes(data)
        ocr = get_persian_ocr()
        results = ocr.extract(img)
        full_text = "\n".join(r["text"] for r in results)
        log.info(f"Persian OCR: {len(results)} regions in {file.filename}")
        return JSONResponse({"text": full_text, "regions": results})
    except Exception as e:
        log.error(f"Persian OCR error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/plate", summary="Detect and read license plates from an image")
async def plate_ocr(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Image file required.")
    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")
    try:
        data = await file.read()
        img = read_image_from_bytes(data)
        ocr = get_plate_ocr()
        plates = ocr.read(img)
        results = [
            {
                "text": p.ocr_text,
                "confidence": round(p.confidence, 3),
                "box": {"x1": p.box[0], "y1": p.box[1], "x2": p.box[2], "y2": p.box[3]},
            }
            for p in plates
        ]
        log.info(f"Plate OCR: {len(results)} plate(s) in {file.filename}")
        return JSONResponse({"count": len(results), "plates": results})
    except Exception as e:
        log.error(f"Plate OCR error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
