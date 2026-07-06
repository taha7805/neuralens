from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes.yolo_routes import router as yolo_router
from api.routes.face_routes import router as face_router
from api.routes.ocr_routes import router as ocr_router
from utils.logger import get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("NeuraLens API started.")
    yield
    log.info("NeuraLens API shutting down.")


app = FastAPI(
    title="NeuraLens API",
    description=(
        "Unified Computer Vision API — "
        "YOLOv8 Detection · Face Recognition · Persian OCR · License Plate OCR"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict in production: e.g. ["https://YOUR_DOMAIN"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(yolo_router, prefix="/api/v1")
app.include_router(face_router, prefix="/api/v1")
app.include_router(ocr_router, prefix="/api/v1")


@app.get("/", tags=["Health"])
async def root():
    return {"status": "ok", "service": "NeuraLens", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
async def health():
    return JSONResponse({"status": "healthy"})
