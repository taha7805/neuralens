import threading
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from detection.yolo.yolo_detector import YOLODetector
from utils.image_utils import read_image_from_bytes
from utils.helpers import format_confidence
from config.settings import settings
from utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/yolo", tags=["YOLO Detection"])

_detector: YOLODetector | None = None
_detector_lock = threading.Lock()


def get_detector() -> YOLODetector:
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = YOLODetector(
                    model_path=str(settings.paths.models_dir / "yolov8n.pt"),
                    confidence=settings.yolo.confidence_threshold,
                    iou=settings.yolo.iou_threshold,
                    device=settings.yolo.device,
                )
    return _detector


@router.post("/detect", summary="Detect objects in an image using YOLOv8")
async def detect_objects(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")
    try:
        data = await file.read()
        img = read_image_from_bytes(data)
        detector = get_detector()
        detections = detector.detect(img)
        results = [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": round(d.confidence, 3),
                "box": {"x1": d.box[0], "y1": d.box[1], "x2": d.box[2], "y2": d.box[3]},
            }
            for d in detections
        ]
        log.info(f"YOLO detected {len(results)} objects in {file.filename}")
        return JSONResponse({"count": len(results), "detections": results})
    except Exception as e:
        log.error(f"YOLO detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
