import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"


def _load_yaml() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_cfg = _load_yaml()


@dataclass
class YOLOConfig:
    model_path: str = _cfg["yolo"]["model_path"]
    confidence_threshold: float = _cfg["yolo"]["confidence_threshold"]
    iou_threshold: float = _cfg["yolo"]["iou_threshold"]
    max_det: int = _cfg["yolo"]["max_det"]
    device: str = _cfg["yolo"]["device"]


@dataclass
class FaceConfig:
    tolerance: float = _cfg["face"]["tolerance"]
    model: str = _cfg["face"]["model"]
    upsample: int = _cfg["face"]["upsample"]
    unknown_label: str = _cfg["face"]["unknown_label"]


@dataclass
class OCRConfig:
    languages: List[str] = field(default_factory=lambda: _cfg["ocr"]["languages"])
    gpu: bool = _cfg["ocr"]["gpu"]
    paragraph: bool = _cfg["ocr"]["paragraph"]


@dataclass
class PlateConfig:
    languages: List[str] = field(default_factory=lambda: _cfg["plate"]["languages"])
    confidence_threshold: float = _cfg["plate"]["confidence_threshold"]


@dataclass
class PathsConfig:
    base_dir: Path = BASE_DIR
    models_dir: Path = BASE_DIR / _cfg["paths"]["models_dir"]
    assets_dir: Path = BASE_DIR / _cfg["paths"]["assets_dir"]
    faces_dir: Path = BASE_DIR / _cfg["paths"]["faces_dir"]
    screenshots_dir: Path = BASE_DIR / _cfg["paths"]["screenshots_dir"]
    logs_dir: Path = BASE_DIR / _cfg["paths"]["logs_dir"]


@dataclass
class AppSettings:
    name: str = _cfg["app"]["name"]
    version: str = _cfg["app"]["version"]
    debug: bool = _cfg["app"]["debug"]
    host: str = _cfg["app"].get("host", "0.0.0.0")

    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    plate: PlateConfig = field(default_factory=PlateConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


settings = AppSettings()

# Ensure required directories exist
for attr in ["models_dir", "assets_dir", "faces_dir", "screenshots_dir", "logs_dir"]:
    getattr(settings.paths, attr).mkdir(parents=True, exist_ok=True)
